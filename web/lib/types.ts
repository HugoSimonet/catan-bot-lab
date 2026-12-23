// Shapes of the JSON produced by the Rust engine / Python exporter.

export type XY = [number, number];

export interface Topology {
  tile_coords: XY[];
  tile_xy: XY[];
  node_xy: XY[];
  tile_nodes: number[][];
  tile_neighbors: number[][];
  node_tiles: number[][];
  node_neighbors: number[][];
  node_edges: number[][];
  edge_nodes: [number, number][];
  port_edges: number[];
}

export interface Board {
  tile_resource: number[]; // 0..4 resources, 5 desert
  tile_number: number[]; // 0 for desert
  port_type: number[]; // 0..4 = 2:1 of resource, 5 = 3:1
  node_port: number[]; // 255 = none
}

// serde: {"type": "Roll"} | {"type": "BuildRoad", "args": 12} | {"type": "MaritimeTrade", "args": [4, 0]}
export type Action =
  | { type: "Roll" | "EndTurn" | "BuyDev" | "PlayKnight" | "PlayRoadBuilding" }
  | { type: "BuildSettlement" | "BuildCity" | "BuildRoad" | "PlayMonopoly" | "MoveRobber" | "Steal" | "Discard"; args: number }
  | { type: "PlayYearOfPlenty" | "MaritimeTrade"; args: [number, number] };

export type Phase =
  | "SetupSettlement"
  | "SetupRoad"
  | "PreRoll"
  | "Discard"
  | "MoveRobber"
  | "Steal"
  | "Main"
  | "RoadBuilding"
  | "GameOver";

export interface Frame {
  turn: number;
  actor: number;
  action: Action;
  text: string;
  roll: number | null;
  robber: number;
  phase: Phase;
  hands: number[][];
  dev_cards: number[][];
  vp: number[];
  knights: number[];
  road_length: number[];
  longest_road: number | null;
  largest_army: number | null;
}

export interface Replay {
  version: number;
  seed: number;
  players: string[];
  topology: Topology;
  board: Board;
  robber_start: number;
  winner: number | null;
  turns: number;
  frames: Frame[];
}

export interface ReplayMeta {
  id: string;
  title: string;
  description?: string;
  players: string[];
  winner: number | null;
  turns: number;
  featured?: boolean;
}

export interface BotRow {
  bot: string;
  games: number;
  wins: number;
  win_rate: number;
  ci_low: number;
  ci_high: number;
  avg_vp: number;
  settlements?: number;
  cities?: number;
  roads?: number;
  dev_bought?: number;
  knights?: number;
  trades?: number;
  produced?: number;
  lr_in_wins?: number | null;
  la_in_wins?: number | null;
  turns_in_wins?: number | null;
}

export interface SweepPoint {
  value: number;
  win_rate: number;
  ci_low: number;
  ci_high: number;
}

export interface Sweep {
  preset: string;
  param: string;
  label: string;
  default: number;
  points: SweepPoint[];
}

export interface TuningResult {
  preset: string;
  start_win_rate: number;
  end_win_rate: number;
  changes: { param: string; from: number; to: number }[];
}

export interface CurvePoint {
  update: number;
  decisions: number;
  games: number;
  stage: string;
  win_rate: number; // training win rate (rolling)
  eval?: Record<string, { win_rate: number; ci_low: number; ci_high: number }>;
}

export interface EvalRow {
  table: string[];
  games: number;
  win_rate: number;
  ci_low: number;
  ci_high: number;
  avg_vp: number;
  /** Win rate of the best strategy bot when it takes the learner's seat at the same table. */
  baseline?: { bot: string; win_rate: number; ci_low: number; ci_high: number };
  /** Win rates of the three strategy bots in the same games. */
  opponents?: { bot: string; win_rate: number; ci_low: number; ci_high: number }[];
  checkpoint?: string;
  /** Present when the agent played with decision-time look-ahead. */
  lookahead?: Partial<LookaheadStats>;
}

export interface StyleRow {
  bot: string;
  [metric: string]: string | number;
}

export interface Summary {
  generated_at: string;
  engine: { random_games_per_sec: number; bot_games_per_sec: number; threads: number };
  totals: { games_simulated: number };
  tournament: {
    games: number;
    bots: BotRow[];
    seat_win_rate: number[];
    ratings?: { bot: string; mu: number; sigma: number; ordinal: number }[];
    resource_mix?: { bot: string; wood: number; brick: number; sheep: number; wheat: number; ore: number }[];
  };
  tuning?: TuningResult[];
  sweeps?: Sweep[];
  training?: {
    curve: CurvePoint[];
    decisions: number;
    games: number;
    hours: number;
    eval_tables: string[][];
    /** Training runs in order; later phases continue from the previous one's weights. */
    phases?: TrainingPhase[];
  };
  evaluation?: EvalRow[];
  improvements?: Improvements;
  lookahead_variants?: { checkpoint: string; table: string[]; variants: LookaheadVariant[] };
  /** Re-tuning the look-ahead on the phase-2b network (tuning seeds, not the evaluation seeds). */
  lookahead_tuning?: LookaheadTuning;
  /** Re-tuning it again on round 1's network, starting from the settings chosen above. */
  lookahead_retuning?: LookaheadTuning;
  /** Tuning its opening settlement placements, from the settings above, then from round one's choice. */
  lookahead_opening?: LookaheadTuning;
  lookahead_opening2?: LookaheadTuning;
  /** Plan #5: sequential halving and a tree search over the agent's later moves, on top of the value network. */
  lookahead_search?: LookaheadTuning;
  /** Learning from the look-ahead (expert iteration), one entry per trained network. */
  distill?: DistillRun[];
  /** Separate value networks trained to score the look-ahead's futures (`overnight value`). */
  value_net?: ValueNetSummary;
  /** Plan #4: the published network copied into a bigger one, then more PPO (`overnight phase3`). */
  phase3?: Phase3Summary;
  /** Plan #5: learning from the chosen search (`overnight expert`), one entry per round. */
  expert?: ExpertRun[];
  style?:{ metrics: { key: string; label: string; format?: "pct" | "num" }[]; rows: StyleRow[] };
}

export interface TrainingPhase {
  run: string;
  /** Global update number at which this phase starts. */
  start_update: number;
  updates: number;
  decisions: number;
  games: number;
  hours: number;
  /** Pairwise "beats" rate against each opponent type, averaged over the phase's last 100 updates (bot_*, snapshots_mean). */
  beat: Record<string, number>;
  config: {
    batch: number;
    lr: number;
    lr_final: number;
    final_stage: string;
    /** Share of opponent seats in the final stage: strategy bots, frozen past copies, the agent itself. */
    opponent_mix: { bots: number; snapshots: number; self: number };
  };
}

export interface LookaheadStats {
  k: number;
  sims: number;
  threshold: number;
  margin: number;
  opponent: string;
  horizon: string;
  min_prior: number;
  /** Rounds of opponents' turns played before scoring (1 = the agent's next turn). */
  turns: number;
  /** Opening settlements only (null = the settings above): shortlist, futures per move, turns ahead. */
  setup_k?: number | null;
  setup_sims?: number | null;
  setup_min_prior?: number | null;
  setup_turns?: number | null;
  /** Rounds of sequential halving at the root (0 or absent: every candidate gets `sims` futures). */
  halving?: number;
  /** Tree search over the agent's later moves in the futures (absent: the network's favourite). */
  tree?: boolean;
  decisions: number;
  searched: number;
  changed: number;
  searched_frac: number;
  changed_frac: number;
}

export interface ImprovementStep {
  key: string;
  label: string;
  /** A side experiment that explains a step rather than improving on it. */
  ablation?: boolean;
  checkpoint?: string;
  games: number;
  win_rate: number;
  ci_low: number;
  ci_high: number;
  avg_vp: number;
  opponent_win_rate: Record<string, number>;
  /** Win rate by the agent's seat (first to last to place a settlement); older steps may not record it. */
  seat_win_rate?: number[];
  seconds: number;
  lookahead: Partial<LookaheadStats>;
}

export interface Improvements {
  table: string[];
  steps: ImprovementStep[];
  baseline: { bot: string; win_rate: number; ci_low: number; ci_high: number; games: number };
}

export interface LookaheadVariant {
  key: string;
  label: string;
  games: number;
  win_rate: number;
  ci_low: number;
  ci_high: number;
  seconds: number;
  lookahead: Partial<LookaheadStats>;
}

export interface LookaheadTuning {
  checkpoint: string;
  table: string[];
  seed: number;
  chosen: { key: string; label: string; overrides: Record<string, unknown>; win_rate: number };
  /** Settings every variant starts from (empty = the defaults). */
  base: Record<string, unknown>;
  variants: TuningVariant[];
}

export interface TuningVariant {
  key: string;
  label: string;
  /** The full settings played. */
  overrides: Record<string, unknown>;
  /** What this variant changed from the base settings (absent in the first tuning run). */
  change?: Record<string, unknown> | null;
  /** Uses knowledge a player wouldn't have: measured, never chosen. */
  diagnostic?: boolean;
  games: number;
  win_rate: number;
  ci_low: number;
  ci_high: number;
  seconds: number;
  searched_frac: number | null;
  changed_frac: number | null;
}

export interface DistillEpoch {
  epoch: number;
  /** Held-out searched decisions where the network's top move is the look-ahead's choice. */
  agree_with_lookahead: number;
  keeps_old_choice: number;
  /** Squared error of the value head against the game result, on held-out decisions. */
  value_mse: number;
  rows: number;
  minutes?: number;
}

export interface DistillRun {
  /** distill_r1, distill_r2, distill_r1_soft (the ablation). */
  key: string;
  init: string;
  train_rows: number;
  /** Soft-target temperature; null = the look-ahead's choice as the target. */
  tau: number | null;
  epochs: number;
  history: DistillEpoch[];
  /** The game sets it learned from (later rounds also use the earlier rounds' games). */
  generation: {
    checkpoint: string;
    games: number;
    rows: number;
    searched_rows: number;
    hours: number;
    turns: number;
    searched_frac: number;
    changed_frac: number;
  }[];
}

/** A network's move probabilities against the search's choices, on the held-out decisions of a round's games. */
export interface PolicyShapeNet {
  /** "before" (the network that played the games) or "after" (the one trained on them). */
  key: string;
  checkpoint: string;
  /** Searched decisions where its favourite is the search's choice. */
  agree: number;
  /** ... where the search kept / changed the playing network's favourite. */
  agree_kept: number;
  agree_changed: number;
  /** Average probability it gives the search's choice (all searched decisions / where the search changed the move). */
  p_choice: number;
  p_choice_changed: number;
  entropy: number;
  /** Average number of moves with probability at least `min_prior`. */
  candidates: number;
}

export interface PolicyShape {
  rows: number;
  searched: number;
  changed: number;
  min_prior: number;
  nets: PolicyShapeNet[];
}

export interface ExpertRun extends DistillRun {
  policy_shape?: PolicyShape;
}

/** Held-out value error (squared, against +1 win / −1/3 loss) and win AUC, overall and by game stage. */
export interface ValueMetrics {
  value_mse: number;
  /** Chance that a position from a game the agent won is rated above one from a game it lost (0.5 = guessing). */
  win_auc: number;
  stages: { stage: string; value_mse: number; win_auc: number }[];
}

export interface ValueNet {
  key: string;
  label: string;
  /** "base" (the policy network's size) or "big". */
  size: string;
  weights: number;
  train_rows: number;
  validation_rows: number;
  epochs: number;
  best_epoch: number;
  /** Started from the policy network's weights (else from scratch). */
  from_policy: boolean;
  /** Part of each target is another value network's prediction `horizon` turns later (weight 1 − lam). */
  bootstrap: boolean;
  horizon: number | null;
  lam: number | null;
  hours: number;
  best: ValueMetrics;
}

export interface ValueNetSummary {
  /** Key of the network the look-ahead uses ("own" = the policy network's own value head). */
  chosen: string;
  /** Games played without look-ahead to record positions from. */
  generation: {
    checkpoint: string;
    games: number;
    rows: number;
    win_rate: number;
    hours: number;
    explore: number;
    keep: number;
  };
  /** The policy network's own value head on the same held-out positions. */
  baseline: ValueMetrics;
  nets: ValueNet[];
}

export interface Phase3Summary {
  /** `catanbot.grow`: a bigger network trained to play like the published one. */
  grow: {
    teacher: string;
    size: string;
    config: { hidden: number; blocks: number; ent: number; rounds: number };
    weights: number;
    steps: number;
    batch: number;
    games: number;
    hours: number;
    /** Share of the teacher's moves sampled from its policy instead of its favourite. */
    explore: number;
    /** From this fraction of the steps on, the student plays and the teacher labels its positions. */
    student_from: number;
    /** On held-out positions: how often the student's favourite move is the teacher's, and the KL between them. */
    final: { agree: number; kl: number; value_mse: number };
    /** Weights of the published network it copies. */
    teacher_weights?: number;
  };
  /** PPO from the grown network (configs/phase3.yaml). */
  ppo?: {
    updates: number;
    total_updates: number;
    games: number;
    decisions: number;
    hours: number;
    lr: number;
    lr_final: number;
    epochs: number;
    eval_games: number;
    eval_tables: string[][];
    entropy_start: number;
    entropy_end: number;
    /** Every 100 updates; update 0 is the grown network on the same games (no entropy recorded). */
    curve: { update: number; entropy: number | null; eval: Record<string, { win_rate: number; ci_low: number; ci_high: number }> }[];
  };
}
