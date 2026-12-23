//! Tree search over the agent's own moves in the imagined futures (plan #5).
//!
//! [`Rollouts`](crate::search::Rollouts) plays every later decision of the agent in an imagined future with
//! the policy's favourite move. Here those decisions form a search tree, one per request:
//!
//! - A **node** is what the agent can see at one of its decisions: its observation and legal moves. Futures
//!   with different hidden cards or dice that it can't tell apart share a node; a dice roll it can see leads
//!   to a different node.
//! - Every future that reaches a node picks a move with **PUCT**: the average score of the futures that
//!   tried the move before, plus `c_puct` x its policy probability (prior) x sqrt(visits of the node) /
//!   (1 + visits of the move). A move nobody tried yet counts as the node's average score minus `fpu`.
//! - Opponents are still played by stand-in bots, the hidden cards and dice are still re-dealt per future
//!   (the same `sim_seed`s as the rollouts, so candidates share futures), futures stop at the same horizon
//!   ([`Horizon`]) and the value network scores where they stopped.
//!
//! Futures run in **waves** ([`TreeSearch::start`]). Within a wave the futures of one request advance one
//! after another (requests in parallel). A move picked by a future still in flight counts as a visit
//! without a score ("virtual visit"), which spreads the wave over the moves in proportion to their priors
//! when `c_puct > 0`. A new node needs the policy's probabilities: the future waits for them
//! ([`TreeSearch::pending`], [`TreeSearch::give_priors`]), and every other future that reaches the same node
//! waits with it, so each node is evaluated once. Futures that reached the horizon are scored by the caller
//! ([`TreeSearch::leaves`], [`TreeSearch::backup`]); finished games are scored here. Scores are backed up
//! along the path after each wave, so later waves follow what earlier ones found.
//!
//! With `c_puct = 0` and a very large `fpu`, every node picks the policy's favourite and the search plays
//! exactly the futures of [`Rollouts`](crate::search::Rollouts) (tested below).

use std::collections::HashMap;

use rayon::prelude::*;

use crate::actions::{Action, NUM_ACTIONS};
use crate::bots::BotSpec;
use crate::obs::{OBS_SIZE, encode};
use crate::rng::Rng;
use crate::search::{Horizon, Job, SearchConfig, SearchRequest, Status, determinize, sim_seed};
use crate::state::GameState;

#[derive(Clone, Copy, Debug)]
pub struct TreeConfig {
    /// Weight of the prior against the average score at the agent's later decisions.
    pub c_puct: f32,
    /// An untried move counts as the node's average score minus this.
    pub fpu: f32,
}

/// Parent of the nodes reached right after a root candidate.
const ROOT: u32 = u32::MAX;

struct Node {
    /// Legal moves (engine order) and their policy probabilities; empty until expanded.
    actions: Vec<Action>,
    prior: Vec<f32>,
    /// Finished futures through each move, their summed scores, and futures still in flight.
    n: Vec<u32>,
    w: Vec<f32>,
    virt: Vec<u32>,
    expanded: bool,
    /// The edge leading here: (parent node or `ROOT`, move index or candidate).
    parent: (u32, u32),
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Step {
    /// Can advance.
    Run,
    /// Waiting for the policy's probabilities at this node (one future per node asks for them).
    NeedPrior(u32),
    /// Waiting for another future's request for this node.
    Wait(u32),
    /// Reached the horizon: waiting for its score.
    NeedValue,
    Done,
}

struct Future {
    job: Job,
    /// Candidate index at the root.
    k: usize,
    /// Moves picked so far: (node, move index).
    path: Vec<(u32, u32)>,
    /// Where the next node hangs: (node or `ROOT`, move index or candidate).
    at: (u32, u32),
    /// The node of the decision the future is waiting at, once known.
    node: Option<u32>,
    step: Step,
}

struct Tree {
    state: GameState,
    me: u8,
    candidates: Vec<Action>,
    nodes: Vec<Node>,
    children: HashMap<(u32, u32, u64), u32>,
    futures: Vec<Future>,
    /// Per candidate: summed scores and number of scored futures (all waves).
    sum: Vec<f64>,
    count: Vec<u32>,
    priors_asked: u64,
}

/// Hash of what `me` sees at a decision: its observation and its legal moves.
fn info_key(s: &GameState, obs: &mut [f32], mask: &mut [bool], legal: &mut Vec<Action>) -> u64 {
    encode(s, obs);
    s.action_mask(legal, mask);
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut mix = |x: u64| {
        h = (h ^ x).wrapping_mul(0x100_0000_01B3).rotate_left(29);
    };
    for &x in obs.iter() {
        mix(x.to_bits() as u64);
    }
    for (i, chunk) in mask.chunks(64).enumerate() {
        let bits = chunk
            .iter()
            .enumerate()
            .fold(0u64, |b, (j, &m)| b | ((m as u64) << j));
        mix(bits ^ ((i as u64) << 56));
    }
    // Final avalanche (splitmix64).
    h ^= h >> 30;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^ (h >> 31)
}

impl Tree {
    fn edge_mean(&self, (parent, i): (u32, u32)) -> Option<f32> {
        if parent == ROOT {
            let k = i as usize;
            return (self.count[k] > 0).then(|| (self.sum[k] / self.count[k] as f64) as f32);
        }
        let p = &self.nodes[parent as usize];
        let i = i as usize;
        (p.n[i] > 0).then(|| p.w[i] / p.n[i] as f32)
    }

    /// PUCT choice at an expanded node.
    fn select(&self, node: u32, tc: &TreeConfig) -> usize {
        let nd = &self.nodes[node as usize];
        let (n_sum, w_sum) =
            nd.n.iter()
                .zip(&nd.w)
                .fold((0u32, 0f32), |(a, b), (&n, &w)| (a + n, b + w));
        let visits: u32 = n_sum + nd.virt.iter().sum::<u32>();
        let mean = if n_sum > 0 {
            w_sum / n_sum as f32
        } else {
            self.edge_mean(nd.parent).unwrap_or(0.0)
        };
        let first = mean - tc.fpu;
        let explore = tc.c_puct * (visits.max(1) as f32).sqrt();
        let mut best = 0;
        let mut best_key = (f32::NEG_INFINITY, f32::NEG_INFINITY);
        for i in 0..nd.actions.len() {
            let q = if nd.n[i] > 0 {
                nd.w[i] / nd.n[i] as f32
            } else {
                first
            };
            let score = q + explore * nd.prior[i] / (1 + nd.n[i] + nd.virt[i]) as f32;
            // Ties go to the higher prior, then to the earlier move (as the policy's argmax).
            let key = (score, nd.prior[i]);
            if key.0 > best_key.0 || (key.0 == best_key.0 && key.1 > best_key.1) {
                best = i;
                best_key = key;
            }
        }
        best
    }

    fn backup(&mut self, f: usize, v: f32) {
        let fut = &mut self.futures[f];
        for &(node, i) in &fut.path {
            let nd = &mut self.nodes[node as usize];
            let i = i as usize;
            nd.n[i] += 1;
            nd.w[i] += v;
            nd.virt[i] -= 1;
        }
        self.sum[fut.k] += v as f64;
        self.count[fut.k] += 1;
        fut.step = Step::Done;
    }

    /// Advance every future of this request as far as it can go.
    fn drive(&mut self, opps: &[BotSpec], cfg: &SearchConfig, h: &Horizon, tc: &TreeConfig) {
        let mut legal = Vec::with_capacity(64);
        let mut obs = vec![0.0f32; OBS_SIZE];
        let mut mask = vec![false; NUM_ACTIONS];
        for f in 0..self.futures.len() {
            loop {
                match self.futures[f].step {
                    Step::Run => {}
                    Step::Wait(n) | Step::NeedPrior(n) if self.nodes[n as usize].expanded => {
                        self.futures[f].step = Step::Run;
                    }
                    _ => break,
                }
                match self.futures[f].job.status {
                    Status::Terminal(v) => {
                        self.backup(f, v);
                        break;
                    }
                    Status::Leaf => {
                        self.futures[f].step = Step::NeedValue;
                        break;
                    }
                    Status::Pending => {}
                }
                // A decision of `me` before the horizon: find its node.
                let node = match self.futures[f].node {
                    Some(n) => n,
                    None => {
                        let fut = &self.futures[f];
                        let key = info_key(&fut.job.state, &mut obs, &mut mask, &mut legal);
                        let at = fut.at;
                        let n = match self.children.get(&(at.0, at.1, key)) {
                            Some(&n) => n,
                            None => {
                                let n = self.nodes.len() as u32;
                                self.nodes.push(Node {
                                    actions: Vec::new(),
                                    prior: Vec::new(),
                                    n: Vec::new(),
                                    w: Vec::new(),
                                    virt: Vec::new(),
                                    expanded: false,
                                    parent: at,
                                });
                                self.children.insert((at.0, at.1, key), n);
                                self.futures[f].node = Some(n);
                                self.futures[f].step = Step::NeedPrior(n);
                                self.priors_asked += 1;
                                break;
                            }
                        };
                        self.futures[f].node = Some(n);
                        n
                    }
                };
                if !self.nodes[node as usize].expanded {
                    self.futures[f].step = Step::Wait(node);
                    break;
                }
                let i = self.select(node, tc);
                let nd = &mut self.nodes[node as usize];
                nd.virt[i] += 1;
                let a = nd.actions[i];
                let fut = &mut self.futures[f];
                debug_assert!(fut.job.state.is_legal(a), "node moves must be legal");
                fut.path.push((node, i as u32));
                fut.at = (node, i as u32);
                fut.node = None;
                fut.job.play(a, opps, cfg, h, &mut legal);
            }
        }
    }
}

/// Tree search for a batch of decisions (see the module documentation). Usage: [`TreeSearch::new`], then
/// for each wave [`start`](TreeSearch::start), [`pending`](TreeSearch::pending) /
/// [`give_priors`](TreeSearch::give_priors) until nothing is pending, [`leaves`](TreeSearch::leaves) /
/// [`backup`](TreeSearch::backup); finally [`totals`](TreeSearch::totals).
pub struct TreeSearch {
    trees: Vec<Tree>,
    k_max: usize,
    opps: Vec<BotSpec>,
    cfg: SearchConfig,
    horizon: Horizon,
    tree: TreeConfig,
}

/// Futures are addressed as request << 32 | index within the request's wave.
fn split_id(id: i64) -> (usize, usize) {
    ((id >> 32) as usize, (id & 0xFFFF_FFFF) as usize)
}

impl TreeSearch {
    pub fn new(
        requests: &[SearchRequest],
        k_max: usize,
        opps: Vec<BotSpec>,
        cfg: SearchConfig,
        horizon: Horizon,
        tree: TreeConfig,
    ) -> Result<TreeSearch, String> {
        if opps.is_empty() {
            return Err("at least one stand-in bot spec".into());
        }
        if horizon.policy_opponents {
            return Err("the tree search plays opponents with the stand-in bots only".into());
        }
        let trees = requests
            .iter()
            .map(|req| Tree {
                state: *req.state,
                me: req.state.acting,
                candidates: req.candidates.iter().copied().take(k_max).collect(),
                nodes: Vec::new(),
                children: HashMap::new(),
                futures: Vec::new(),
                sum: vec![0.0; k_max],
                count: vec![0; k_max],
                priors_asked: 0,
            })
            .collect();
        Ok(TreeSearch {
            trees,
            k_max,
            opps,
            cfg,
            horizon,
            tree,
        })
    }

    /// Start a wave: futures `j0..j1` (seeds as in the rollouts) for every candidate with `alive[r * k + k]`.
    /// The previous wave must be finished (backed up).
    pub fn start(&mut self, alive: &[bool], j0: usize, j1: usize) -> Result<(), String> {
        if alive.len() != self.trees.len() * self.k_max {
            return Err(format!(
                "expected {} alive flags, got {}",
                self.trees.len() * self.k_max,
                alive.len()
            ));
        }
        if self
            .trees
            .iter()
            .any(|t| t.futures.iter().any(|f| f.step != Step::Done))
        {
            return Err("the previous wave isn't finished".into());
        }
        let (k_max, cfg) = (self.k_max, &self.cfg);
        let (opps, h, tc) = (&self.opps, &self.horizon, &self.tree);
        self.trees.par_iter_mut().enumerate().for_each(|(r, t)| {
            t.futures.clear();
            let root_setup = t.state.is_setup();
            let mut legal = Vec::with_capacity(64);
            for j in j0..j1 {
                let seed = sim_seed(cfg, r, j);
                let base = determinize(&t.state, t.me, &mut Rng::new(seed));
                for (k, &a) in t.candidates.iter().enumerate() {
                    if !alive[r * k_max + k] {
                        continue;
                    }
                    let mut state = base;
                    state.apply(a);
                    let mut job = Job::new(r * k_max + k, t.me, (j, seed), None, state, root_setup);
                    job.advance(opps, cfg, h, &mut legal);
                    t.futures.push(Future {
                        job,
                        k,
                        path: Vec::new(),
                        at: (ROOT, k as u32),
                        node: None,
                        step: Step::Run,
                    });
                }
            }
            t.drive(opps, cfg, h, tc);
        });
        Ok(())
    }

    fn collect(&self, want: impl Fn(Step) -> bool) -> (Vec<i64>, Vec<f32>, Vec<bool>) {
        let picked: Vec<(i64, &GameState)> = self
            .trees
            .iter()
            .enumerate()
            .flat_map(|(r, t)| {
                t.futures
                    .iter()
                    .enumerate()
                    .filter(|(_, f)| want(f.step))
                    .map(move |(i, f)| (((r as i64) << 32) | i as i64, &f.job.state))
            })
            .collect();
        let mut obs = vec![0.0; picked.len() * OBS_SIZE];
        let mut mask = vec![false; picked.len() * NUM_ACTIONS];
        obs.par_chunks_mut(OBS_SIZE)
            .zip(mask.par_chunks_mut(NUM_ACTIONS))
            .zip(picked.par_iter())
            .for_each_init(
                || Vec::with_capacity(64),
                |legal, ((o, m), (_, s))| {
                    encode(s, o);
                    s.action_mask(legal, m);
                },
            );
        (picked.into_iter().map(|(id, _)| id).collect(), obs, mask)
    }

    /// Futures waiting for the policy's probabilities at a new node: (ids, observations, masks).
    pub fn pending(&self) -> (Vec<i64>, Vec<f32>, Vec<bool>) {
        self.collect(|s| matches!(s, Step::NeedPrior(_)))
    }

    /// The policy's (masked) logits for each pending future (`ids.len() * NUM_ACTIONS`), then advance.
    pub fn give_priors(&mut self, ids: &[i64], logits: &[f32]) -> Result<(), String> {
        if logits.len() != ids.len() * NUM_ACTIONS {
            return Err(format!(
                "expected {} logits, got {}",
                ids.len() * NUM_ACTIONS,
                logits.len()
            ));
        }
        let mut legal = Vec::with_capacity(64);
        let mut touched = vec![false; self.trees.len()];
        for (row, &id) in ids.iter().enumerate() {
            let (r, f) = split_id(id);
            let t = self
                .trees
                .get_mut(r)
                .ok_or_else(|| format!("future {id} out of range"))?;
            let fut = t
                .futures
                .get(f)
                .ok_or_else(|| format!("future {id} out of range"))?;
            let Step::NeedPrior(n) = fut.step else {
                return Err(format!("future {id} isn't waiting for probabilities"));
            };
            fut.job.state.legal_actions(&mut legal);
            let acting = fut.job.state.acting;
            let lg = &logits[row * NUM_ACTIONS..(row + 1) * NUM_ACTIONS];
            let raw: Vec<f32> = legal.iter().map(|a| lg[a.to_index(acting)]).collect();
            let top = raw.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let e: Vec<f32> = raw.iter().map(|x| (x - top).exp()).collect();
            let z: f32 = e.iter().sum();
            let nd = &mut t.nodes[n as usize];
            let m = legal.len();
            nd.actions = legal.clone();
            nd.prior = e.iter().map(|x| x / z).collect();
            nd.n = vec![0; m];
            nd.w = vec![0.0; m];
            nd.virt = vec![0; m];
            nd.expanded = true;
            touched[r] = true;
        }
        let (cfg, opps, h, tc) = (&self.cfg, &self.opps, &self.horizon, &self.tree);
        self.trees
            .par_iter_mut()
            .zip(touched.par_iter())
            .filter(|(_, t)| **t)
            .for_each(|(t, _)| t.drive(opps, cfg, h, tc));
        Ok(())
    }

    /// Futures that reached the horizon, to be scored: (ids, observations, masks).
    pub fn leaves(&self) -> (Vec<i64>, Vec<f32>, Vec<bool>) {
        self.collect(|s| s == Step::NeedValue)
    }

    /// Scores of the leaves, backed up along their paths.
    pub fn backup(&mut self, ids: &[i64], values: &[f32]) -> Result<(), String> {
        if ids.len() != values.len() {
            return Err(format!("{} ids but {} values", ids.len(), values.len()));
        }
        for (&id, &v) in ids.iter().zip(values) {
            let (r, f) = split_id(id);
            let t = self
                .trees
                .get_mut(r)
                .ok_or_else(|| format!("future {id} out of range"))?;
            if t.futures.get(f).map(|x| x.step) != Some(Step::NeedValue) {
                return Err(format!("future {id} isn't waiting for a score"));
            }
            t.backup(f, v);
        }
        Ok(())
    }

    /// Per slot (request * k + candidate): summed scores and number of scored futures, over all waves.
    pub fn totals(&self) -> (Vec<f32>, Vec<i32>) {
        let sum = self
            .trees
            .iter()
            .flat_map(|t| t.sum.iter().map(|&x| x as f32))
            .collect();
        let count = self
            .trees
            .iter()
            .flat_map(|t| t.count.iter().map(|&x| x as i32))
            .collect();
        (sum, count)
    }

    /// (nodes in all trees, the largest tree, policy evaluations asked for).
    pub fn stats(&self) -> (usize, usize, u64) {
        (
            self.trees.iter().map(|t| t.nodes.len()).sum(),
            self.trees.iter().map(|t| t.nodes.len()).max().unwrap_or(0),
            self.trees.iter().map(|t| t.priors_asked).sum(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::Rollouts;
    use crate::sim::build_bots;

    fn cfg(sims: usize) -> SearchConfig {
        SearchConfig {
            sims,
            win: 1.0,
            loss: -1.0 / 3.0,
            seed: 11,
            max_steps: 20_000,
        }
    }

    /// Bot games stopped at a real decision of seat 0 (main phase, or opening placements with `setup`).
    fn roots(setup: bool) -> Vec<GameState> {
        let spec = BotSpec::preset("balanced").unwrap();
        let mut states = Vec::new();
        for seed in 0..12u64 {
            let mut bots = build_bots(&[&spec; 4], seed);
            let mut s = GameState::new(seed);
            let mut buf = Vec::new();
            for _ in 0..(40 + 31 * seed as usize) {
                if s.is_over() {
                    break;
                }
                s.legal_actions(&mut buf);
                let wanted = if setup {
                    s.is_setup()
                } else {
                    s.phase == crate::state::Phase::Main
                };
                if buf.len() > 1 && s.acting == 0 && wanted {
                    break;
                }
                let a = bots[s.acting as usize].act(&s, &buf);
                s.apply(a);
            }
            if !s.is_over() && (!setup || s.is_setup()) {
                states.push(s);
            }
        }
        states
    }

    fn requests(states: &[GameState]) -> Vec<SearchRequest<'_>> {
        let mut buf = Vec::new();
        states
            .iter()
            .map(|s| {
                s.legal_actions(&mut buf);
                SearchRequest {
                    state: s,
                    candidates: buf.iter().copied().take(3).collect(),
                }
            })
            .collect()
    }

    /// A deterministic stand-in policy whose logits depend on the observation.
    fn logits(obs: &[f32], mask: &[bool]) -> Vec<f32> {
        let mut out = Vec::with_capacity(mask.len() * NUM_ACTIONS);
        for (o, m) in obs.chunks(OBS_SIZE).zip(mask.chunks(NUM_ACTIONS)) {
            let h = o.iter().fold(0u64, |h, x| {
                (h ^ x.to_bits() as u64).wrapping_mul(0x100_0000_01B3)
            });
            for (a, &legal) in m.iter().enumerate() {
                let x = (h ^ (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9)
                    >> 40;
                out.push(if legal {
                    x as f32 / (1 << 20) as f32
                } else {
                    -1e9
                });
            }
        }
        out
    }

    fn argmax(l: &[f32]) -> Vec<i64> {
        l.chunks(NUM_ACTIONS)
            .map(|r| {
                let mut b = 0;
                for (i, &x) in r.iter().enumerate() {
                    if x > r[b] {
                        b = i;
                    }
                }
                b as i64
            })
            .collect()
    }

    fn run_tree(ts: &mut TreeSearch, alive: &[bool], j0: usize, j1: usize) -> (Vec<i64>, Vec<f32>) {
        ts.start(alive, j0, j1).unwrap();
        for _ in 0..10_000 {
            let (ids, obs, mask) = ts.pending();
            if ids.is_empty() {
                let (ids, obs, _) = ts.leaves();
                return (ids, obs);
            }
            ts.give_priors(&ids, &logits(&obs, &mask)).unwrap();
        }
        panic!("the tree search did not finish");
    }

    fn equals_rollouts(setup: bool, h: Horizon) {
        let spec = BotSpec::preset("balanced").unwrap();
        let states = roots(setup);
        assert!(!states.is_empty());
        let reqs = requests(&states);
        let sims = 6;
        // The rollouts, the policy playing its favourite moves.
        let mut ro = Rollouts::new(&reqs, 3, vec![spec.clone()], cfg(sims), h);
        for _ in 0..10_000 {
            let (ids, obs, mask) = ro.pending();
            if ids.is_empty() {
                break;
            }
            ro.step(&ids, &argmax(&logits(&obs, &mask))).unwrap();
        }
        let b = ro.leaves();
        // The tree search, every node picking the favourite.
        let greedy = TreeConfig {
            c_puct: 0.0,
            fpu: 1e9,
        };
        let mut ts = TreeSearch::new(&reqs, 3, vec![spec], cfg(sims), h, greedy).unwrap();
        let alive: Vec<bool> = reqs
            .iter()
            .flat_map(|r| (0..3).map(move |k| k < r.candidates.len()))
            .collect();
        let (ids, obs) = run_tree(&mut ts, &alive, 0, sims);
        // Same leaves, in the same order (request, then future), for the same slots.
        assert!(!b.obs.is_empty());
        assert_eq!(obs, b.obs);
        let slots: Vec<i32> = ids
            .iter()
            .map(|&id| {
                let (r, f) = split_id(id);
                (r * 3 + ts.trees[r].futures[f].k) as i32
            })
            .collect();
        assert_eq!(slots, b.leaf_slot);
        ts.backup(&ids, &vec![0.0; ids.len()]).unwrap();
        let (sum, count) = ts.totals();
        assert_eq!(count, b.count);
        for (a, b) in sum.iter().zip(&b.terminal_sum) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn greedy_tree_plays_the_rollouts_futures() {
        equals_rollouts(false, Horizon::next_turn(40));
        equals_rollouts(
            false,
            Horizon {
                turns: 2,
                ..Horizon::next_turn(40)
            },
        );
        equals_rollouts(
            true,
            Horizon {
                turns: 2,
                past_setup: true,
                ..Horizon::next_turn(40)
            },
        );
    }

    #[test]
    fn tree_search_explores_and_backs_up() {
        let spec = BotSpec::preset("balanced").unwrap();
        let states = roots(false);
        let reqs = requests(&states);
        let h = Horizon {
            turns: 2,
            ..Horizon::next_turn(40)
        };
        let tc = TreeConfig {
            c_puct: 2.0,
            fpu: 0.0,
        };
        let mut ts = TreeSearch::new(&reqs, 3, vec![spec.clone()], cfg(8), h, tc).unwrap();
        let alive: Vec<bool> = reqs
            .iter()
            .flat_map(|r| (0..3).map(move |k| k < r.candidates.len()))
            .collect();
        // Two waves; the second only for the first candidate of each request.
        let first_only: Vec<bool> = alive
            .iter()
            .enumerate()
            .map(|(i, &a)| a && i % 3 == 0)
            .collect();
        for (j0, j1, alive) in [(0, 4, &alive), (4, 8, &first_only)] {
            let (ids, _) = run_tree(&mut ts, alive, j0, j1);
            let v: Vec<f32> = ids.iter().map(|&id| (id % 7) as f32 / 10.0).collect();
            ts.backup(&ids, &v).unwrap();
            // Every future is scored; nothing is left in flight.
            for t in &ts.trees {
                assert!(t.futures.iter().all(|f| f.step == Step::Done));
                for nd in &t.nodes {
                    assert!(nd.virt.iter().all(|&x| x == 0));
                    assert!(nd.expanded);
                }
            }
        }
        let (_, count) = ts.totals();
        for (r, req) in reqs.iter().enumerate() {
            for k in 0..3 {
                let want = match (k < req.candidates.len(), k) {
                    (false, _) => 0,
                    (true, 0) => 8,
                    (true, _) => 4,
                };
                assert_eq!(count[r * 3 + k], want);
            }
        }
        // With exploration, some node was visited through more than one move.
        assert!(ts.trees.iter().any(|t| {
            t.nodes
                .iter()
                .any(|nd| nd.n.iter().filter(|&&n| n > 0).count() >= 2)
        }));
        let (nodes, _, asked) = ts.stats();
        assert_eq!(nodes as u64, asked);
        // Waves must be finished before the next one starts, and ids are checked.
        let mut ts = TreeSearch::new(&reqs, 3, vec![spec], cfg(8), h, tc).unwrap();
        ts.start(&alive, 0, 2).unwrap();
        assert!(ts.start(&alive, 2, 4).is_err());
        assert!(ts.backup(&[0], &[0.0]).is_err());
        assert!(ts.give_priors(&[1 << 40], &[0.0; NUM_ACTIONS]).is_err());
    }
}
