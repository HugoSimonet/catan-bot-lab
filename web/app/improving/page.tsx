import type { Metadata } from "next";
import Link from "next/link";

import { Legend, LineChart, WinRateBars } from "@/components/charts";
import { SUMMARY, finalStep, mainSteps } from "@/lib/data";
import { botColor, botLabel, compact, fmtInt, pct } from "@/lib/theme";
import type { DistillRun, ImprovementStep, LookaheadTuning, TrainingPhase, ValueMetrics } from "@/lib/types";

export const metadata: Metadata = {
  title: "Making it stronger",
  description:
    "What happened after the first training run: a diagnosis, more training against the strongest strategies, a look-ahead before uncertain moves, re-tuning it, teaching the network from its own look-ahead, a deeper look at the opening placements, a separate network to judge positions, a bigger network, a deeper search and learning from it.",
};

const STEP_COLORS = { alone: "#e8a3ad", lookahead: "#d1495b", final: "#9e2235" };
const hasLookahead = (st?: ImprovementStep) => st?.lookahead?.searched_frac != null;

/** Look-ahead settings used when the data doesn't say (matches LookaheadConfig defaults). */
const DEFAULT_LA = { k: 4, sims: 8, threshold: 1.01, min_prior: 0.02 };

const prob = (x: number) => pct(x, x < 0.01 ? 1 : 0);

const pts = (d: number) => `${d >= 0 ? "+" : "−"}${Math.abs(100 * d).toFixed(1)} pts`;

export default function Improving() {
  const s = SUMMARY;
  const imp = s.improvements;
  const phases = s.training?.phases ?? [];
  const p1 = phases.find((p) => p.run === "main");
  const p2 = phases.find((p) => p.run === "phase2");
  const p2b = phases.find((p) => p.run === "phase2b");
  const step = (key: string) => imp?.steps.find((x) => x.key === key);
  const steps = mainSteps();
  const first = step("phase1");
  const final = finalStep();
  // The published network on its own (the same checkpoint without look-ahead).
  const finalAlone = steps.find((st) => st.checkpoint === final?.checkpoint && !hasLookahead(st)) ?? step("distill_r1");
  const searchStep = step("search");
  const valueStep = step("distill_r1_value");
  const searchKept = !!searchStep && final === searchStep;
  // Learning from that search (section 11): the best round with the search, and whether it is the published agent.
  const expertBest = mainSteps()
    .filter((st) => /^expert_r\d+_search$/.test(st.key))
    .sort((a, b) => b.win_rate - a.win_rate)[0];
  const expertKept = !!final && /^expert_r\d+_search$/.test(final.key);
  const deeper = searchKept || expertKept;
  const base = imp?.baseline;
  const lav = s.lookahead_variants;
  // The look-ahead as first built (the diagram); the re-tuning is section 4.
  const baseLa = step("phase2b_lookahead")?.lookahead ?? step("phase1_lookahead")?.lookahead;
  const la = { ...DEFAULT_LA, ...(baseLa ?? lav?.variants[lav.variants.length - 1]?.lookahead ?? {}) };
  const variant = (key: string) => lav?.variants.find((v) => v.key === key);
  const distill = s.distill ?? [];
  const ceiling = s.lookahead_retuning?.variants.find((v) => v.diagnostic);
  const ceilingBase = s.lookahead_retuning?.variants.find((v) => v.key === "base");
  const cols = [p1, p2, p2b].filter((ph): ph is TrainingPhase => !!ph);

  return (
    <article className="flex flex-col gap-14">
      <header className="max-w-3xl">
        <p className="text-sm font-semibold uppercase tracking-[0.18em] text-accent">After the first training run</p>
        <h1 className="mt-2 font-display text-4xl font-semibold">Making the AI stronger</h1>
        <p className="mt-4 text-lg leading-relaxed text-muted">
          The first run ended close but short.
          {first && base && (
            <>
              {" "}Against the three strongest strategies the agent won <strong className="text-fg">{pct(first.win_rate)}</strong>{" "}
              of its games, while the tuned {botLabel(base.bot)} bot, put in the same seat, won{" "}
              <strong className="text-fg">{pct(base.win_rate)}</strong>.
            </>
          )}{" "}
          {expertKept ? "Eight" : searchKept ? "Seven" : "Six"} changes followed: more training aimed at the opponents
          it was losing to, a look-ahead that imagines the next turns before an uncertain move, re-tuning that
          look-ahead (twice), teaching the network from the look-ahead&apos;s own games, a deeper look-ahead for the
          opening placements,{deeper ? " " : " and "}a separate network to judge the positions the look-ahead imagines
          {expertKept
            ? ", more imagined futures for its close calls, and teaching the network again, from that deeper search"
            : searchKept
              ? ", and more imagined futures for its close calls"
              : ""}
          .
          {final && first && final !== first && (
            <>
              {" "}Together they take it to <strong className="text-fg">{pct(final.win_rate)}</strong> ({pts(final.win_rate - first.win_rate)}).
            </>
          )}
          {s.phase3 && " A bigger network was stronger on its own but weaker with the look-ahead."}
          {searchStep && !deeper && valueStep && (
            <>
              {" "}More imagined futures for the look-ahead&apos;s close calls then won{" "}
              <strong className="text-fg">{pct(searchStep.win_rate)}</strong> on the same games (
              {pts(searchStep.win_rate - valueStep.win_rate)})
              {expertBest ? ", and teaching the network from that deeper search won " : "."}
              {expertBest && (
                <>
                  <strong className="text-fg">{pct(expertBest.win_rate)}</strong> (
                  {pts(expertBest.win_rate - searchStep.win_rate)} more).
                </>
              )}
            </>
          )}
          {searchStep && searchKept && expertBest && (
            <>
              {" "}Teaching the network from that deeper search then won{" "}
              <strong className="text-fg">{pct(expertBest.win_rate)}</strong> on the same games (
              {pts(expertBest.win_rate - searchStep.win_rate)}).
            </>
          )}
        </p>
      </header>

      {imp && (
        <section>
          <SectionTitle
            title="Step by step"
            sub={`Every step plays the same ${fmtInt(steps[0].games)} games (same boards and dice) against ${imp.table
              .map(botLabel)
              .join(", ")}, all seats rotated. No setting was chosen on these games.`}
          />
          <div className="card p-4 sm:p-6">
            <WinRateBars
              reference={0.25}
              wideLabels
              rows={[
                ...steps.map((st) => ({
                  label: st.label,
                  value: st.win_rate,
                  lo: st.ci_low,
                  hi: st.ci_high,
                  note: st === final ? "final" : undefined,
                  color: st === final ? STEP_COLORS.final : hasLookahead(st) ? STEP_COLORS.lookahead : STEP_COLORS.alone,
                })),
                ...(base
                  ? [{
                      label: `${botLabel(base.bot)} in the same seat`,
                      value: base.win_rate,
                      lo: base.ci_low,
                      hi: base.ci_high,
                      color: botColor(base.bot),
                    }]
                  : []),
              ]}
            />
            <div className="mt-4">
              <Legend
                items={[
                  { name: "network alone", color: STEP_COLORS.alone },
                  { name: "with look-ahead", color: STEP_COLORS.lookahead },
                  { name: "published agent", color: STEP_COLORS.final },
                  ...(base ? [{ name: `${botLabel(base.bot)} bot in the agent's seat`, color: botColor(base.bot) }] : []),
                ]}
              />
            </div>
          </div>
          {final && base && <Verdict final={final} base={base} />}
        </section>
      )}

      {p1 && (
        <section className="grid gap-8 lg:grid-cols-[1fr_1.1fr] lg:items-start">
          <div className="prose-body">
            <SectionTitle title="1 · Diagnosis: who was it practising against?" />
            <p>
              In the first run&apos;s final stage, a self-play league, each opponent seat was a strategy bot only half
              of the time. The other half went to frozen copies of the agent and to the agent itself.
            </p>
            <p>
              The training log keeps a pairwise score for every opponent: how often the agent finished ahead of it.
              Against its own past copies the agent was already ahead about half the time or more. Against the
              opponents it actually had to beat, it was behind: it finished ahead of Balanced in{" "}
              {pct(p1.beat.bot_balanced ?? 0, 0)} of games and of Road Builder in {pct(p1.beat.bot_road_builder ?? 0, 0)}.
              Much of its practice went to opponents it already handled.
            </p>
          </div>
          <div className="flex flex-col gap-4">
            <div className="card p-4 sm:p-5">
              <h3 className="font-semibold">Pairwise score at the end of the first run</h3>
              <p className="mt-1 text-sm text-muted">
                Share of games the agent finished ahead of each opponent (win, or more points), over its last 100 updates.
              </p>
              <div className="mt-4">
                <WinRateBars
                  reference={0.5}
                  referenceLabel="even (50%)"
                  max={1}
                  rows={beatRows(p1)}
                />
              </div>
            </div>
            <MixCard phases={phases} />
          </div>
        </section>
      )}

      {p2 && p1 && (
        <section>
          <SectionTitle
            title="2 · More training where it loses"
            sub={`${fmtInt(p2.updates)} more PPO updates starting from the first run's final weights: ${compact(p2.decisions)} decisions over ${compact(p2.games)} games (${p2.hours.toFixed(1)} h)${p2b ? `, then ${fmtInt(p2b.updates)} more as phase 2b (${p2b.hours.toFixed(1)} h)` : ""}`}
          />
          <div className="grid gap-4 lg:grid-cols-[1fr_1.4fr]">
            <div className="card overflow-x-auto p-2 sm:p-4">
              <table className="data">
                <thead>
                  <tr>
                    <th />
                    {cols.map((ph) => (
                      <th key={ph.run}>{phaseName(ph.run)}</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td>Opponent seats that are strategy bots</td>
                    {cols.map((ph) => (
                      <td key={ph.run} className={ph === p1 ? "" : "font-semibold"}>{pct(ph.config.opponent_mix.bots, 0)}</td>
                    ))}
                  </tr>
                  <tr>
                    <td>Past copies / itself</td>
                    {cols.map((ph) => (
                      <td key={ph.run}>{pct(ph.config.opponent_mix.snapshots, 0)} / {pct(ph.config.opponent_mix.self, 0)}</td>
                    ))}
                  </tr>
                  <tr>
                    <td>Decisions per update</td>
                    {cols.map((ph) => (
                      <td key={ph.run}>{fmtInt(ph.config.batch)}</td>
                    ))}
                  </tr>
                  <tr>
                    <td>Learning rate</td>
                    {cols.map((ph) => (
                      <td key={ph.run}>{ph.config.lr} → {ph.config.lr_final}</td>
                    ))}
                  </tr>
                </tbody>
              </table>
              <p className="px-2 pb-1 pt-3 text-xs text-muted">
                Strategy bots are still picked by prioritised fictitious self-play, so the ones it beats least come up most.
              </p>
            </div>
            <div className="card p-4 sm:p-6">
              <Phase2Curve phase1={p1} phase2={p2} phase2b={p2b} />
            </div>
          </div>
          <p className="mt-4 max-w-3xl text-muted">
            Over the last 100 updates of phase 2 the agent finished ahead of {botLabel("balanced")} in{" "}
            {pct(p2.beat.bot_balanced ?? 0, 0)} of its training games ({pct(p1.beat.bot_balanced ?? 0, 0)} at the end of
            the first run) and ahead of {botLabel("road_builder")} in {pct(p2.beat.bot_road_builder ?? 0, 0)} (
            {pct(p1.beat.bot_road_builder ?? 0, 0)}).
            {step("phase1") && step("phase2") && (
              <>
                {" "}On the same {fmtInt(step("phase2")!.games)} evaluation games, the network on its own goes from{" "}
                {pct(step("phase1")!.win_rate)} to <strong className="text-fg">{pct(step("phase2")!.win_rate)}</strong>{" "}
                ({pts(step("phase2")!.win_rate - step("phase1")!.win_rate)}).
              </>
            )}
            {p2b && step("phase2") && step("phase2b") && (
              <>
                {" "}Phase 2b ran the same recipe for {fmtInt(p2b.updates)} more updates with a lower learning rate
                and added another {pts(step("phase2b")!.win_rate - step("phase2")!.win_rate)}, to{" "}
                {pct(step("phase2b")!.win_rate)}.
              </>
            )}
          </p>
        </section>
      )}

      <section>
        <SectionTitle
          title="3 · Look-ahead: imagining the next turn"
          sub="The network is trained to choose instantly. At decision time there's room to think first."
        />
        <LookaheadDiagram k={la.k} sims={la.sims} minPrior={la.min_prior} />
        <div className="prose-body mt-6 max-w-3xl">
          <p>
            Most of the time the agent is sure of its move: its policy puts nearly all the probability on one option.
            {la.threshold > 1
              ? ` At every decision where it sees two or more plausible moves (each at least ${prob(la.min_prior)} likely),`
              : ` When its favourite move is below ${pct(la.threshold, 0)},`}{" "}
            the look-ahead shortlists up to {la.k} of them and plays each one forward in {la.sims} imagined futures.
            Each future re-deals what the agent can&apos;t see (opponents&apos; cards, the development deck, the
            dice), so it never peeks, and every candidate gets the <em>same</em> {la.sims} futures, so they are
            compared on equal luck. The agent finishes its turn with its own policy, stand-in opponents play their
            turns, and the agent&apos;s own value network scores the position at its first decision after theirs,
            normally the start of its next turn. The candidate with the best average score is played.
          </p>
          {first && step("phase1_lookahead") && step("phase2") && step("phase2_lookahead") && (
            <p>
              The two improvements stack. On the same evaluation games, look-ahead adds{" "}
              {pts(step("phase1_lookahead")!.win_rate - first.win_rate)} to the first agent and{" "}
              {pts(step("phase2_lookahead")!.win_rate - step("phase2")!.win_rate)} to the phase-2 network, overriding
              its policy on {pct(step("phase2_lookahead")!.lookahead.changed_frac ?? 0, 0)} of its decisions.
            </p>
          )}
        </div>
        {lav && lav.variants.length > 1 && (
          <div className="mt-6 grid gap-4 lg:grid-cols-[1.2fr_1fr] lg:items-start">
            <div className="card overflow-x-auto p-2 sm:p-4">
              <table className="data">
                <thead>
                  <tr>
                    <th>Variant</th>
                    <th>Win rate</th>
                    <th>95% CI</th>
                    <th>vs policy alone</th>
                    <th>Moves changed</th>
                  </tr>
                </thead>
                <tbody>
                  {lav.variants.map((v) => (
                    <tr key={v.key}>
                      <td>{v.label}</td>
                      <td className="font-semibold">{pct(v.win_rate, 1)}</td>
                      <td>{pct(v.ci_low, 1)} – {pct(v.ci_high, 1)}</td>
                      <td>{v.key === lav.variants[0].key ? "–" : pts(v.win_rate - lav.variants[0].win_rate)}</td>
                      <td>{v.lookahead.changed_frac != null ? pct(v.lookahead.changed_frac, 1) : "–"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="px-2 pb-1 pt-3 text-xs text-muted">
                First-run agent, {fmtInt(lav.variants[0].games)} games per variant on the same seeds, against{" "}
                {lav.table.map(botLabel).join(", ")}. &quot;Moves changed&quot;: share of all its decisions where the
                look-ahead overrode the policy. The settings were chosen on these games; every other result on this page
                uses different games.
              </p>
            </div>
            <div className="prose-body">
              <h3>The first version didn&apos;t work</h3>
              <p>
                The first version scored each candidate at the agent&apos;s very next decision. That compares
                positions taken at different moments: a bank trade keeps the turn going and was scored immediately,
                while &quot;end turn&quot; was scored only after three opponents had rolled and built. It overrode the
                policy on about half of the moves it examined and gained almost nothing; more imagined futures
                didn&apos;t help.
              </p>
              <p>
                The fix was to play every candidate to the same point, the agent&apos;s next turn, on the same
                imagined futures
                {variant("turn") && variant("none") ? ` (${pts(variant("turn")!.win_rate - variant("none")!.win_rate)})` : ""}.
                Only overriding the policy when the gain is clear rescued part of the first version, whose
                comparisons were noisy, but adds nothing once every candidate faces the same futures. The final
                version instead looks at more decisions with fewer futures each.
              </p>
            </div>
          </div>
        )}
      </section>

      {s.lookahead_tuning && <RetuneSection step={step} />}

      {distill.some((d) => d.key === "distill_r1") && <DistillSection step={step} runs={distill} />}

      {s.lookahead_retuning && <RetuneAgainSection step={step} />}

      {s.lookahead_opening && <OpeningSection step={step} />}

      {s.value_net && <ValueNetSection step={step} />}

      {s.phase3 && <Phase3Section step={step} />}

      {s.lookahead_search && <SearchSection step={step} />}

      {s.expert && <ExpertSection step={step} />}

      <section className="prose-body max-w-3xl">
        <h2 className="font-display text-2xl font-semibold">What the look-ahead is allowed to know</h2>
        <ul>
          <li>
            <strong>No peeking.</strong> Opponents&apos; hidden cards are re-dealt from the cards the agent can&apos;t
            see, keeping each opponent&apos;s hand size; the development deck is reshuffled; the dice are re-seeded.
            The real future is never used.
          </li>
          <li>
            <strong>Its own judgement.</strong> The agent&apos;s moves inside the imagined futures come from its own
            policy, and the score from{" "}
            {s.value_net && s.value_net.chosen !== "own"
              ? "a separate value network trained on its own games (section 8)"
              : "its own value network"}
            : nothing about how to play is hand-written.
          </li>
          <li>
            <strong>A stand-in for opponents.</strong> In the imagined futures, every opponent is played by the
            Balanced bot. The real opponents can be different strategies: the look-ahead doesn&apos;t know who it is
            playing. A mix of all five strategies, or the agent&apos;s own network, did no better as stand-ins
            {ceiling && ceilingBase && (
              <>
                , and even the real opponents gained only {pts(ceiling.win_rate - ceilingBase.win_rate)} in a
                ceiling test (section 6)
              </>
            )}
            .
          </li>
          <li>
            <strong>A cost.</strong> Games take longer, because hundreds of imagined turns are simulated in Rust and
            scored on the GPU for each uncertain move.
            {final && hasLookahead(final) && finalAlone && (
              <>
                {" "}With 512 games in parallel, a game with the published agent takes about{" "}
                {Math.round((1000 * final.seconds) / final.games)} ms with look-ahead instead of{" "}
                {((1000 * finalAlone.seconds) / finalAlone.games).toFixed(1)} ms for its network
                alone: still a fraction of a second per game.
              </>
            )}
          </li>
        </ul>
        <p>
          The full results are on the <Link href="/results/">results page</Link>, and the code is in{" "}
          <code>crates/catan-core/src/search.rs</code>, <code>python/catanbot/lookahead.py</code>,{" "}
          <code>python/catanbot/distill.py</code> and <code>python/catanbot/value.py</code>.
        </p>
      </section>
    </article>
  );
}

function SectionTitle({ title, sub }: { title: string; sub?: string }) {
  return (
    <div className="mb-4">
      <h2 className="font-display text-2xl font-semibold">{title}</h2>
      {sub && <p className="mt-1 text-sm text-muted">{sub}</p>}
    </div>
  );
}

function Verdict({ final, base }: { final: ImprovementStep; base: { bot: string; win_rate: number; ci_low: number; ci_high: number } }) {
  const above = final.ci_low > base.ci_high;
  const below = final.ci_high < base.ci_low;
  const parity = final.ci_low > 0.25;
  let text: string;
  if (above) {
    text = `The improved agent now wins more often than ${botLabel(base.bot)} does from the same seat, and the confidence intervals don't overlap.`;
  } else if (below) {
    text = `The improved agent is still behind ${botLabel(base.bot)} playing from the same seat.`;
  } else {
    text = `The improved agent is now level with ${botLabel(base.bot)} playing from the same seat: the confidence intervals overlap.`;
  }
  return (
    <p className="mt-4 max-w-3xl text-muted">
      {text}{" "}
      {parity ? "It is clearly above the 25% break-even of a four-player table." : "It is not yet clearly above the 25% break-even of a four-player table."}
    </p>
  );
}

function beatRows(p: TrainingPhase) {
  const order: [string, string, string][] = [
    ["snapshots_mean", "Its past copies (avg)", "#e8a3ad"],
    ["bot_dev_rush", botLabel("dev_rush"), botColor("dev_rush")],
    ["bot_port_master", botLabel("port_master"), botColor("port_master")],
    ["bot_ows", botLabel("ows"), botColor("ows")],
    ["bot_balanced", botLabel("balanced"), botColor("balanced")],
    ["bot_road_builder", botLabel("road_builder"), botColor("road_builder")],
  ];
  return order
    .filter(([k]) => p.beat[k] != null)
    .map(([k, label, color]) => ({ label, value: p.beat[k], color }));
}

function MixCard({ phases }: { phases: TrainingPhase[] }) {
  const parts: [keyof TrainingPhase["config"]["opponent_mix"], string, string][] = [
    ["bots", "Strategy bots", "#2a6f97"],
    ["snapshots", "Past copies", "#e8a3ad"],
    ["self", "Itself", "#d1495b"],
  ];
  const name = (run: string) => (run === "main" ? "First run (league stage)" : "Phase 2 and 2b");
  return (
    <div className="card p-4 sm:p-5">
      <h3 className="font-semibold">Who sat at its table</h3>
      <p className="mt-1 text-sm text-muted">Share of opponent seats by type.</p>
      <div className="mt-4 flex flex-col gap-3">
        {phases.filter((ph) => ph.run !== "phase2b").map((ph) => (
          <div key={ph.run} className="flex flex-col gap-1 text-sm sm:flex-row sm:items-center sm:gap-3">
            <span className="w-48 shrink-0 font-medium">{name(ph.run)}</span>
            <div className="flex h-6 flex-1 overflow-hidden rounded">
              {parts.map(([k, label, color]) =>
                ph.config.opponent_mix[k] > 0 ? (
                  <div key={k} className="flex items-center justify-center text-[11px] font-semibold text-white"
                    style={{ width: `${100 * ph.config.opponent_mix[k]}%`, background: color }}
                    title={`${label}: ${pct(ph.config.opponent_mix[k], 0)}`}>
                    {pct(ph.config.opponent_mix[k], 0)}
                  </div>
                ) : null,
              )}
            </div>
          </div>
        ))}
        <div className="flex flex-wrap gap-3 text-xs text-muted">
          {parts.map(([k, label, color]) => (
            <span key={k} className="inline-flex items-center gap-1">
              <span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: color }} /> {label}
            </span>
          ))}
        </div>
      </div>
    </div>
  );
}

function phaseName(run: string) {
  return run === "main" ? "First run (league)" : run === "phase2" ? "Phase 2" : run === "phase2b" ? "Phase 2b" : run;
}

function Phase2Curve({ phase1, phase2, phase2b }: { phase1: TrainingPhase; phase2: TrainingPhase; phase2b?: TrainingPhase }) {
  const s = SUMMARY.training!;
  const key = s.eval_tables[0]?.join("_");
  if (!key) return null;
  // The last part of the first run for context, then phase 2.
  const from = phase2.start_update - Math.min(2000, phase1.updates);
  const pts = s.curve.filter((c) => c.update >= from && c.eval?.[key]);
  const split = (a: number, b: number) =>
    pts.filter((c) => c.update >= a && c.update <= b).map((c) => ({
      x: c.update,
      y: c.eval![key].win_rate,
      lo: c.eval![key].ci_low,
      hi: c.eval![key].ci_high,
    }));
  const series = [
    { name: "First run (512-game evaluations)", color: "#e8a3ad", points: split(from, phase2.start_update) },
    { name: "Phase 2 (2,048-game evaluations)", color: "#d1495b", points: split(phase2.start_update, phase2b?.start_update ?? Infinity) },
    ...(phase2b ? [{ name: "Phase 2b", color: "#9e2235", points: split(phase2b.start_update, Infinity) }] : []),
  ];
  return (
    <>
      <h3 className="font-semibold">Evaluation win rate during training</h3>
      <p className="mt-1 text-sm text-muted">vs {s.eval_tables[0].map(botLabel).join(", ")}; fixed evaluation seeds.</p>
      <div className="mt-3">
        <LineChart
          series={series}
          xLabel="training update"
          yLabel="win rate"
          xFormat={(v) => compact(v)}
          reference={{ y: 0.25, label: "break-even (25%)" }}
          height={260}
        />
      </div>
      <Legend items={series.map((x) => ({ name: x.name, color: x.color }))} />
    </>
  );
}

function LookaheadDiagram({ k, sims, minPrior }: { k: number; sims: number; minPrior: number }) {
  const steps: { title: string; body: string }[] = [
    { title: "Shortlist", body: `Up to ${k} moves the policy finds plausible (at least ${prob(minPrior)} likely).` },
    { title: "Re-deal the unknowns", body: `${sims} imagined futures: opponents' cards, the dev deck and the dice re-dealt. The same ${sims} for every move.` },
    { title: "Play to the next turn", body: "The agent finishes its turn with its own policy; stand-in opponents play theirs." },
    { title: "Score and choose", body: "The agent's value network rates where each future ends up. The best average wins." },
  ];
  return (
    <ol className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {steps.map((st, i) => (
        <li key={st.title} className="card relative p-4">
          <div className="flex h-7 w-7 items-center justify-center rounded-full bg-accent/15 font-display text-sm font-semibold text-accent">
            {i + 1}
          </div>
          <h3 className="mt-2 font-semibold">{st.title}</h3>
          <p className="mt-1 text-sm leading-relaxed text-muted">{st.body}</p>
          {i < steps.length - 1 && (
            <span aria-hidden className="absolute -right-2.5 top-1/2 hidden -translate-y-1/2 text-lg text-muted lg:block">→</span>
          )}
        </li>
      ))}
    </ol>
  );
}

type StepFn = (key: string) => ImprovementStep | undefined;

function RetuneSection({ step }: { step: StepFn }) {
  const t = SUMMARY.lookahead_tuning!;
  const base = t.variants.find((v) => v.key === "base") ?? t.variants[0];
  const v = (key: string) => t.variants.find((x) => x.key === key);
  // "Combined: turns2, setup" -> the variants' own labels.
  const label = (x: { key: string; label: string }) =>
    x.key === "combined" && x.label.includes(":")
      ? `Combined: ${x.label.split(":")[1].split(",").map((k) => v(k.trim())?.label ?? k.trim()).join(" + ")}`
      : x.label;
  const before = step("phase2b_lookahead");
  const after = step("phase2b_tuned");
  const turns2 = v("turns2");
  const setup = v("setup");
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const singles = t.variants.filter((x) => x.key !== base.key && x.key !== "combined").length;
  return (
    <section>
      <SectionTitle
        title="4 · Re-tuning the look-ahead"
        sub={`Its settings had been chosen for the first agent. On the phase-2b network, ${singles} changes were tried on ${fmtInt(base.games)} tuning games each (not the evaluation games), against ${t.table.map(botLabel).join(", ")}.`}
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="card overflow-x-auto p-2 sm:p-4">
          <table className="data">
            <thead>
              <tr>
                <th>Change</th>
                <th>Win rate</th>
                <th>95% CI</th>
                <th>vs before</th>
                <th>Per game</th>
              </tr>
            </thead>
            <tbody>
              {t.variants.map((x) => (
                <tr key={x.key} className={x.key === t.chosen.key ? "font-semibold" : ""}>
                  <td>{label(x)}{x.key === t.chosen.key ? " (chosen)" : ""}</td>
                  <td>{pct(x.win_rate, 1)}</td>
                  <td>{pct(x.ci_low, 1)} – {pct(x.ci_high, 1)}</td>
                  <td>{x.key === base.key ? "–" : pts(x.win_rate - base.win_rate)}</td>
                  <td>{ms(x)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-2 pb-1 pt-3 text-xs text-muted">
            The same games for every row. Changes that gained at least half a point were then combined, and the best
            row was kept.
          </p>
        </div>
        <div className="prose-body">
          {turns2 && (
            <p>
              One change stood out: <strong>imagining two rounds of opponents&apos; turns</strong> instead of one (
              {pts(turns2.win_rate - base.win_rate)}). Some moves probably pay off only a turn later, like a
              development card, which can&apos;t be played on the turn it&apos;s bought, or a road towards a
              settlement spot.
            </p>
          )}
          <p>
            {setup && (
              <>
                Playing the opening placements to the end of setup helped a little ({pts(setup.win_rate - base.win_rate)}),
                but added nothing on top of two turns.{" "}
              </>
            )}
            More imagined futures and a wider shortlist barely moved the result, and letting the agent&apos;s own network
            play the opponents was slower and no better.
          </p>
          {before && after && (
            <p>
              Looking two turns ahead doubles the time per game. On the evaluation games it takes phase 2b from{" "}
              {pct(before.win_rate)} to <strong>{pct(after.win_rate)}</strong> ({pts(after.win_rate - before.win_rate)}).
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

function DistillSection({ step, runs }: { step: StepFn; runs: DistillRun[] }) {
  const r1 = runs.find((d) => d.key === "distill_r1")!;
  const r2 = runs.find((d) => d.key === "distill_r2");
  const soft = runs.find((d) => d.key === "distill_r1_soft");
  const g = r1.generation[0];
  const h0 = r1.history[0];
  const h1 = r1.history[r1.history.length - 1];
  const searched = (key: string) => step(key)?.lookahead?.searched_frac;
  const sims = step("distill_r1_tuned")?.lookahead?.sims ?? 16;
  const rows = [
    { key: "phase2b", name: "Phase 2b, before", alone: step("phase2b"), la: step("phase2b_tuned") },
    { key: "r1", name: "Round 1", alone: step("distill_r1"), la: step("distill_r1_tuned") },
    { key: "r2", name: "Round 2", alone: step("distill_r2"), la: step("distill_r2_tuned") },
    { key: "soft", name: "Side test: moves kept", alone: step("distill_r1_soft"), la: step("distill_r1_soft_tuned") },
  ].filter((r) => r.alone && r.la);
  const before = step("phase2b_tuned");
  const after = step("distill_r1_tuned");
  const cards = [
    {
      title: "Play",
      body: `${fmtInt(g.games)} games with the re-tuned look-ahead against all ten tables of three strategies, seats rotated (${g.hours.toFixed(1)} h).`,
    },
    {
      title: "Record",
      body: `${compact(g.rows)} decisions, ${compact(g.searched_rows)} of them searched: the position, the legal moves, the look-ahead's choice and every candidate's score. When a game ends, each of its decisions gets the result.`,
    },
    {
      title: "Train",
      body: `${r1.epochs} passes over the decisions (${Math.round(h1.minutes ?? 0)} min): choose what the look-ahead chose where it searched, keep the old choice elsewhere, and predict the game's result with the value head.`,
    },
  ];
  return (
    <section>
      <SectionTitle
        title="5 · Learning from the look-ahead"
        sub="The look-ahead finds better moves than the network alone. Can the network learn them? (Expert iteration, the idea behind AlphaZero's training.)"
      />
      <ol className="grid gap-3 md:grid-cols-3">
        {cards.map((c, i) => (
          <li key={c.title} className="card p-4">
            <div className="flex h-7 w-7 items-center justify-center rounded-full bg-accent/15 font-display text-sm font-semibold text-accent">
              {i + 1}
            </div>
            <h3 className="mt-2 font-semibold">{c.title}</h3>
            <p className="mt-1 text-sm leading-relaxed text-muted">{c.body}</p>
          </li>
        ))}
      </ol>
      {before && after && step("phase2b") && step("distill_r1") && (
        <p className="mt-5 max-w-3xl text-muted">
          With look-ahead, the new network went from {pct(before.win_rate)} to{" "}
          <strong className="text-fg">{pct(after.win_rate)}</strong> ({pts(after.win_rate - before.win_rate)}) on the
          evaluation games. On its own it barely moved ({pct(step("phase2b")!.win_rate)} →{" "}
          {pct(step("distill_r1")!.win_rate)}). So what did it learn?
        </p>
      )}

      <div className="mt-6 grid gap-6 lg:grid-cols-[1.25fr_1fr] lg:items-start">
        <div className="card overflow-x-auto p-2 sm:p-4">
          <table className="data">
            <thead>
              <tr>
                <th>Network</th>
                <th>Alone</th>
                <th>With look-ahead</th>
                <th>Decisions searched</th>
                <th>Moves changed</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key} className={r.la === after ? "font-semibold" : ""}>
                  <td>{r.name}</td>
                  <td>{pct(r.alone!.win_rate, 1)}</td>
                  <td>{pct(r.la!.win_rate, 1)}</td>
                  <td>{r.la!.lookahead.searched_frac != null ? pct(r.la!.lookahead.searched_frac, 0) : "–"}</td>
                  <td>{r.la!.lookahead.changed_frac != null ? pct(r.la!.lookahead.changed_frac, 0) : "–"}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-2 pb-1 pt-3 text-xs text-muted">
            Evaluation games, all with the re-tuned look-ahead. &quot;Decisions searched&quot;: share of the
            agent&apos;s decisions where the look-ahead compared two or more moves. &quot;Moves changed&quot;: where
            it overrode the network.
          </p>
        </div>
        <div className="prose-body">
          <h3>Not what I expected</h3>
          <p>
            On held-out games the new network picks the look-ahead&apos;s move as often as before (
            {pct(h0.agree_with_lookahead)} → {pct(h1.agree_with_lookahead)}). Most overrides are close calls that{" "}
            {sims} imagined futures can&apos;t separate reliably, so there is no consistent rule to learn. Two other
            things changed: the value head predicts game results better (squared error {h0.value_mse.toFixed(3)} →{" "}
            {h1.value_mse.toFixed(3)}), and the network now gives more weight to the moves the look-ahead tends to
            prefer, so they make the shortlist more often
            {searched("distill_r1_tuned") != null && searched("phase2b_tuned") != null && (
              <>
                : the look-ahead searched {pct(searched("distill_r1_tuned")!, 0)} of decisions instead of{" "}
                {pct(searched("phase2b_tuned")!, 0)}
              </>
            )}
            .
          </p>
          {soft && step("distill_r1_soft_tuned") && before && (
            <p>
              Which one mattered? A side test retrained round 1 on the same games with soft targets: each
              candidate&apos;s probability moves by how much better it scored, so small differences barely count. It
              learned the same value head (error {soft.history[soft.history.length - 1].value_mse.toFixed(3)}) but kept
              the old network&apos;s choices. Its look-ahead searched{" "}
              {pct(searched("distill_r1_soft_tuned") ?? 0, 0)} of decisions and won{" "}
              {pct(step("distill_r1_soft_tuned")!.win_rate)}, no better than phase 2b&apos;s {pct(before.win_rate)}.{" "}
              <strong>The gain came from better shortlists, not from better judgement of positions.</strong>
            </p>
          )}
          {r2 && step("distill_r2_tuned") && (
            <p>
              A second round started from round 1&apos;s network and learned from both rounds&apos; games,{" "}
              {fmtInt(r2.generation.reduce((n, x) => n + x.games, 0))} in all. It pushed the same effect too far: the
              look-ahead searched {pct(searched("distill_r2_tuned") ?? 0, 0)} of decisions and won{" "}
              {pct(step("distill_r2_tuned")!.win_rate)}, less than round 1. Probably, with only {sims} imagined futures
              per move, searching almost every decision lets more moves win on lucky futures. Round 1&apos;s network
              was kept, and the next sections build on it.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

/** Display order of the second re-tune's rows (anything else follows, ceiling tests last). */
const RETUNE_ORDER = ["base", "turns3", "margin1", "margin", "margin4", "prior2"];

function RetuneAgainSection({ step }: { step: StepFn }) {
  const t = SUMMARY.lookahead_retuning!;
  const v = (key: string) => t.variants.find((x) => x.key === key);
  const base = v("base") ?? t.variants[0];
  const chosen = v(t.chosen.key) ?? base;
  const rank = (key: string) => (RETUNE_ORDER.includes(key) ? RETUNE_ORDER.indexOf(key) : RETUNE_ORDER.length);
  const rows = [...t.variants].sort((a, b) => Number(!!a.diagnostic) - Number(!!b.diagnostic) || rank(a.key) - rank(b.key));
  const singles = t.variants.filter((x) => x.key !== base.key && x.key !== "combined").length;
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const before = step("distill_r1_tuned");
  const after = step("distill_r1_retuned");
  const margin = Number(t.chosen.overrides.margin ?? 0);
  const turns3 = v("turns3");
  const prior2 = v("prior2");
  const margin4 = v("margin4");
  const ceiling = t.variants.find((x) => x.diagnostic);
  const searched = before?.lookahead?.searched_frac;
  const searchedBefore = step("phase2b_tuned")?.lookahead?.searched_frac;
  return (
    <section>
      <SectionTitle
        title="6 · Re-tuning it again for the new network"
        sub={`Round 1's network ${searched != null && searchedBefore != null ? `makes the look-ahead search ${pct(searched, 0)} of decisions instead of ${pct(searchedBefore, 0)}, so` : "behaves differently, so"} its settings were tuned again, starting from the current ones (two turns ahead): ${singles} changes on ${fmtInt(base.games)} tuning games each, against ${t.table.map(botLabel).join(", ")}.`}
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="card overflow-x-auto p-2 sm:p-4">
          <table className="data">
            <thead>
              <tr>
                <th>Change</th>
                <th>Win rate</th>
                <th>vs before</th>
                <th>Moves changed</th>
                <th>Per game</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((x) => (
                <tr
                  key={x.key}
                  className={x.key === t.chosen.key ? "font-semibold" : x.diagnostic ? "italic text-muted" : ""}
                >
                  <td>
                    {x.key === base.key ? "Current settings" : x.label}
                    {x.key === t.chosen.key ? " (chosen)" : x.diagnostic ? " (not used)" : ""}
                  </td>
                  <td>{pct(x.win_rate, 1)}</td>
                  <td>{x.key === base.key ? "–" : pts(x.win_rate - base.win_rate)}</td>
                  <td>{x.changed_frac != null ? pct(x.changed_frac, 0) : "–"}</td>
                  <td>{ms(x)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-2 pb-1 pt-3 text-xs text-muted">
            The same games for every row (95% intervals about ±0.8 points; the comparison between rows is tighter, as
            every row faces the same boards and dice). &quot;Moves changed&quot;: share of all its decisions where the
            look-ahead overrode the network.
          </p>
        </div>
        <div className="prose-body">
          <p>
            <strong>Only switching for a clear gain</strong> won. The look-ahead now keeps the network&apos;s move
            unless another one scores at least {margin} higher, on a scale where a win counts 1 and a loss −⅓: about{" "}
            {(75 * margin).toFixed(1)} percentage points of winning chance. That halves the moves it changes (
            {base.changed_frac != null && chosen.changed_frac != null
              ? `${pct(base.changed_frac, 0)} → ${pct(chosen.changed_frac, 0)} of decisions`
              : "about half"}
            ) and gains {pts(chosen.win_rate - base.win_rate)} on the tuning games.
            {margin4?.changed_frac != null && (
              <>
                {" "}At 0.04 it changes only {pct(margin4.changed_frac, 0)} of moves and keeps almost all of that gain.
              </>
            )}{" "}
            Section 5 found that most overrides are close calls {before?.lookahead?.sims ?? 16} imagined futures
            can&apos;t separate. Many of them were luck, and they cost games.
          </p>
          <p>
            {turns3 && (
              <>
                Looking three turns ahead added nothing ({pts(turns3.win_rate - base.win_rate)}) for{" "}
                {Math.round(100 * (ms(turns3) / ms(base) - 1))}% more time per game.{" "}
              </>
            )}
            {prior2 && (
              <>
                A shorter shortlist lost {pts(prior2.win_rate - base.win_rate).replace("−", "")}: it searched fewer
                decisions, round 1&apos;s gain in reverse.
              </>
            )}
          </p>
          {before && after && (
            <p>
              On the evaluation games, the agent goes from {pct(before.win_rate)} to{" "}
              <strong>{pct(after.win_rate)}</strong> ({pts(after.win_rate - before.win_rate)}), at the same cost per
              game.
            </p>
          )}
          {ceiling && (
            <>
              <h3>What if it knew who it was playing?</h3>
              <p>
                In the imagined futures, every opponent is played by the Balanced bot. The ceiling test gave each seat
                the bot really sitting there, which a player can&apos;t know. It gained only{" "}
                {pts(ceiling.win_rate - base.win_rate)}, so teaching the agent to guess its opponents&apos; styles
                from their moves could add at most about that much.
              </p>
            </>
          )}
        </div>
      </div>
    </section>
  );
}

/** "Openings: four turns ahead" -> "Four turns ahead". */
const openingLabel = (label: string) => {
  const s = label.replace(/^Openings:?\s*/, "");
  return s.charAt(0).toUpperCase() + s.slice(1);
};

function OpeningSection({ step }: { step: StepFn }) {
  const rounds = [SUMMARY.lookahead_opening, SUMMARY.lookahead_opening2].filter((t): t is LookaheadTuning => !!t);
  const r1 = rounds[0];
  const v = (key: string) => rounds.flatMap((t) => t.variants).find((x) => x.key === key);
  const base = v("base") ?? r1.variants[0];
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const wide = v("open_wide");
  const wideSims = v("open_wide_sims");
  const deep = v("open_deep");
  const deep6 = v("open_deep6");
  const deep8 = v("open_deep8");
  const sims = v("open_sims");
  const before = step("distill_r1_retuned");
  const mid = step("distill_r1_opening");
  const after = step("distill_r1_opening2") ?? mid;
  const normalSims = before?.lookahead?.sims ?? 16;
  return (
    <section>
      <SectionTitle
        title="7 · A deeper look at the opening"
        sub={`The look-ahead disagrees with the network most on the two opening settlements: on test games it overrode about a third of them, against a fifth of the other moves it searched. They are only two decisions a game, so they can afford a much bigger search. Two rounds of tuning, ${fmtInt(base.games)} tuning games per row, against ${r1.table.map(botLabel).join(", ")}; only the settlement placements change.`}
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="card overflow-x-auto p-2 sm:p-4">
          <table className="data">
            <thead>
              <tr>
                <th>Opening settlements</th>
                <th>Win rate</th>
                <th>vs before</th>
                <th>Per game</th>
              </tr>
            </thead>
            <tbody>
              {rounds.map((t, i) => {
                const b = t.variants.find((x) => x.key === "base") ?? t.variants[0];
                // Each later round starts from the previous round's choice, already shown above.
                const rows = t.variants.filter((x) => i === 0 || x.key !== b.key);
                return [
                  <tr key={`round${i}`}>
                    <td colSpan={4} className="pt-4 text-xs font-semibold uppercase tracking-wide text-muted">
                      Round {i + 1} · from {i === 0 ? "the settings in section 6" : "round 1's choice"}
                    </td>
                  </tr>,
                  ...rows.map((x) => (
                    <tr key={`${i}-${x.key}`} className={x.key === t.chosen.key ? "font-semibold" : ""}>
                      <td>
                        {x.key === b.key ? "Current settings" : openingLabel(x.label)}
                        {x.key === t.chosen.key ? " (chosen)" : ""}
                      </td>
                      <td>{pct(x.win_rate, 1)}</td>
                      <td>{x.key === b.key ? "–" : pts(x.win_rate - b.win_rate)}</td>
                      <td>{ms(x)} ms</td>
                    </tr>
                  )),
                ];
              })}
            </tbody>
          </table>
          <p className="px-2 pb-1 pt-3 text-xs text-muted">
            The same games for every row (95% intervals about ±0.8 points; the comparison between rows is tighter).
            Unless a row says otherwise, the look-ahead compares the spots the network gives at least 0.5%, in{" "}
            {normalSims} imagined futures each, and the rest of the game keeps the settings of section 6.
          </p>
        </div>
        <div className="prose-body">
          {deep && (
            <p>
              <strong>Looking further ahead</strong> won: scoring each spot four turns after placing it instead of two
              gained {pts(deep.win_rate - base.win_rate)}
              {deep6 && deep8 && (
                <>
                  , while six and eight turns added nothing more ({pts(deep6.win_rate - deep.win_rate)} and{" "}
                  {pts(deep8.win_rate - deep.win_rate)})
                </>
              )}
              .
              {sims && (
                <>
                  {" "}Then {Number(sims.overrides.setup_sims)} imagined futures per spot instead of {normalSims} gained
                  another {pts(sims.win_rate - deep.win_rate)}.
                </>
              )}{" "}
              Probably two turns in is too early for the value network to judge a start: a few more rounds of dice let
              each spot&apos;s production show, and more futures average out their luck.
            </p>
          )}
          {wide && (
            <p>
              <strong>A wider shortlist lost</strong> ({pts(wide.win_rate - base.win_rate)} for the network&apos;s top
              12 spots{wideSims ? `, ${pts(wideSims.win_rate - base.win_rate)} even with 64 futures each` : ""}). The
              spots the network dismisses are rightly dismissed, and the best of twelve noisy scores is often just the
              luckiest one.
            </p>
          )}
          {before && after && after !== before && (
            <p>
              On the evaluation games the agent goes from {pct(before.win_rate)}
              {mid && mid !== after ? ` to ${pct(mid.win_rate)}` : ""} to <strong>{pct(after.win_rate)}</strong> (
              {pts(after.win_rate - before.win_rate)}), less than on the tuning games, as expected when the best of
              several rows is picked on them. A game takes {ms(after)} ms instead of {ms(before)}.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

/** "turns 1-19" -> "Turns 1–19". */
const stageLabel = (s: string) => (s.charAt(0).toUpperCase() + s.slice(1)).replace("-", "–");

/** 3000000 -> "3 million", 14769998 -> "14.8 million". */
const millions = (x: number) => `${Number((x / 1e6).toFixed(1))} million`;

function ValueNetSection({ step }: { step: StepFn }) {
  const v = SUMMARY.value_net!;
  const gen = v.generation;
  const chosen = v.nets.find((n) => n.key === v.chosen);
  const big = v.nets.find((n) => n.size === "big");
  const stages = v.baseline.stages.map((st) => st.stage);
  const opening = stages[0];
  const auc = (m: ValueMetrics, stage: string) => m.stages.find((x) => x.stage === stage)?.win_auc ?? NaN;
  const before = step("distill_r1_opening2");
  const after = step("distill_r1_value");
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const rows = [
    { key: "own", label: "The network's own value head", weights: 0, m: v.baseline },
    ...v.nets.map((n) => ({ key: n.key, label: n.label, weights: n.weights, m: n.best })),
  ];
  return (
    <section>
      <SectionTitle
        title="8 · A separate network to judge positions"
        sub="The look-ahead is only as good as the score at the end of each imagined future. That score came from the value head the network learned alongside its moves, and on held-out games it could hardly tell a winning start from a losing one."
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="card overflow-x-auto p-2 sm:p-4">
          <table className="data">
            <thead>
              <tr>
                <th>Scores the futures</th>
                <th>Weights</th>
                <th>Error</th>
                {stages.map((st) => (
                  <th key={st}>{stageLabel(st)}</th>
                ))}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key} className={r.key === v.chosen ? "font-semibold" : ""}>
                  <td>
                    {r.label}
                    {r.key === v.chosen ? " (chosen)" : ""}
                  </td>
                  <td>{r.weights ? compact(r.weights) : "shared"}</td>
                  <td>{r.m.value_mse.toFixed(4)}</td>
                  {stages.map((st) => (
                    <td key={st}>{pct(auc(r.m, st), 0)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-2 pb-1 pt-3 text-xs text-muted">
            On {fmtInt(v.nets[0].validation_rows)} positions from games none of them trained on. Error: mean squared
            difference between the predicted score and the result (+1 for a win, −1/3 for a loss). The stage columns
            say how often a position from a game the agent went on to win is rated above one from a game it lost (50%
            is guessing). Each network had {v.nets[0].epochs} passes over the data.
          </p>
        </div>
        <div className="prose-body">
          <p>
            Section 5&apos;s network played {millions(gen.games)} games on its own, without look-ahead (
            {gen.hours.toFixed(1)} h). They gave {millions(gen.rows)} positions of the kind the look-ahead scores, its
            first decision after the opponents have played and its opening placements, each labelled with who won and
            every player&apos;s final points. At {pct(gen.explore, 0)} of its decisions it played a move sampled from
            its policy instead of its favourite, so the positions also cover moves it wouldn&apos;t choose.
          </p>
          <p>
            Each network learns to predict the winner and, as a side task, every player&apos;s final points.
            {chosen?.bootstrap && chosen.lam != null && (
              <>
                {" "}For the chosen one, wherever the game went on for {chosen.horizon} more turns,{" "}
                {pct(1 - chosen.lam, 0)} of the target is what the network above it in the table predicts at that
                point: much less noisy early on than a single result.
              </>
            )}
            {chosen && (
              <>
                {" "}It beats the old head at every stage, most of all early: it rates a winning opening above a losing
                one {pct(auc(chosen.best, opening), 0)} of the time, against {pct(auc(v.baseline, opening), 0)}. That
                is probably why looking four turns ahead helped the openings in section 7.
              </>
            )}
            {big && chosen && big !== chosen && (
              <>
                {" "}A network with {Math.round(big.weights / chosen.weights)} times the weights, trained from scratch,
                judged openings slightly better ({pct(auc(big.best, opening), 0)}) but was worse later in the game.
              </>
            )}
          </p>
          {before && after && (
            <p>
              On the evaluation games the agent goes from {pct(before.win_rate)} to <strong>{pct(after.win_rate)}</strong>{" "}
              ({pts(after.win_rate - before.win_rate)}). A game takes {ms(after)} ms instead of {ms(before)}: the new
              network only scores positions, so it is cheaper to run than the policy network, which also rates every
              move.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

function Phase3Section({ step }: { step: StepFn }) {
  const p = SUMMARY.phase3!;
  const g = p.grow;
  const ppo = p.ppo;
  const pub = step("distill_r1");
  const pubLa = step("distill_r1_value");
  const big = step("big");
  const p3 = step("phase3");
  const p3La = step("phase3_value");
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const minPrior = pubLa?.lookahead.min_prior;
  const rows = [
    { key: "pub", label: "Section 5's network", weights: g.teacher_weights, alone: pub, la: pubLa },
    { key: "big", label: "Bigger copy", weights: g.weights, alone: big, la: undefined },
    { key: "p3", label: `+ ${fmtInt(ppo?.updates ?? 0)} updates`, weights: g.weights, alone: p3, la: p3La },
  ];
  const table = ppo?.eval_tables[0];
  const key = table?.join("_");
  const curve = key
    ? (ppo?.curve ?? [])
        .filter((c) => c.eval[key])
        .map((c) => ({ x: c.update, y: c.eval[key].win_rate, lo: c.eval[key].ci_low, hi: c.eval[key].ci_high }))
    : [];
  return (
    <section>
      <SectionTitle
        title="9 · A bigger network"
        sub={`Each training phase gained less than the one before, which can mean the network has run out of room. So it was copied into one ${
          g.teacher_weights ? Math.round(g.weights / g.teacher_weights) : 5
        } times bigger and trained further. On its own it got stronger; with the look-ahead, weaker.`}
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="flex flex-col gap-4">
          <div className="card overflow-x-auto p-2 sm:p-4">
            <table className="data">
              <thead>
                <tr>
                  <th>Network</th>
                  <th>Weights</th>
                  <th>Alone</th>
                  <th>With look-ahead</th>
                  <th>Decisions searched</th>
                  <th>Moves changed</th>
                  <th>Time per game</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.key} className={r.key === "pub" ? "font-semibold" : ""}>
                    <td>{r.label}</td>
                    <td>{r.weights ? compact(r.weights) : "–"}</td>
                    <td>{r.alone ? pct(r.alone.win_rate) : "–"}</td>
                    <td>{r.la ? pct(r.la.win_rate) : "–"}</td>
                    <td>{r.la?.lookahead.searched_frac != null ? pct(r.la.lookahead.searched_frac, 0) : "–"}</td>
                    <td>{r.la?.lookahead.changed_frac != null ? pct(r.la.lookahead.changed_frac, 1) : "–"}</td>
                    <td>{r.la ? `${ms(r.la)} ms` : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="px-2 pb-1 pt-3 text-xs text-muted">
              Evaluation games, with the look-ahead of section 8. &quot;Decisions searched&quot;: share of
              the agent&apos;s decisions the look-ahead examined; &quot;moves changed&quot;: share where it overrode
              the policy. The bigger network was not measured with look-ahead before its extra training.
            </p>
          </div>
          {ppo && table && curve.length > 1 && (
            <div className="card p-4 sm:p-6">
              <h3 className="font-semibold">Evaluation win rate during the extra training</h3>
              <p className="mt-1 text-sm text-muted">
                Network alone, vs {table.map(botLabel).join(", ")}; {fmtInt(ppo.eval_games)} games every 100 updates
                on fixed seeds (not the evaluation games above).
              </p>
              <div className="mt-3">
                <LineChart
                  series={[{ name: "Bigger network", color: STEP_COLORS.alone, points: curve }]}
                  xLabel="update"
                  yLabel="win rate"
                  xFormat={(v) => fmtInt(v)}
                  height={240}
                  markers
                />
              </div>
            </div>
          )}
        </div>
        <div className="prose-body">
          <p>
            Training a bigger network from scratch would throw away everything learned so far, so it first learned
            to copy section 5&apos;s network ({compact(g.games)} games, {g.hours.toFixed(1)} h). The smaller network
            played the first {pct(g.student_from, 0)} of them; after that the bigger one played, and the smaller
            one said what it would have done, so it also learned positions its own mistakes lead to. It picks the
            smaller network&apos;s move {pct(g.final.agree, 0)} of the time on positions it never trained on
            {big && pub && (
              <>
                {" "}and wins {pct(big.win_rate)} on its own, against {pct(pub.win_rate)}: the same player in a bigger
                network
              </>
            )}
            .
          </p>
          {ppo && p3 && (
            <p>
              Then {fmtInt(ppo.updates)} more PPO updates with the phase-2b recipe of section 2 (
              {ppo.hours.toFixed(1)} h). On the training checks the win rate first fell, then climbed back (chart).
              On the evaluation games the result wins <strong>{pct(p3.win_rate)}</strong> on its own
              {pub && big && (
                <>
                  {" "}({pts(p3.win_rate - pub.win_rate)} over section 5&apos;s network, {pts(p3.win_rate - big.win_rate)}{" "}
                  over the bigger copy before training)
                </>
              )}
              : the strongest network so far, by a little.
            </p>
          )}
          {ppo && p3La && pubLa && (
            <p>
              With the look-ahead it wins {pct(p3La.win_rate)}, {pts(p3La.win_rate - pubLa.win_rate).replace("−", "")}{" "}
              less than the smaller network with the same look-ahead (section 8). Training made its policy more
              certain: its entropy fell from{" "}
              {ppo.entropy_start.toFixed(2)} to {ppo.entropy_end.toFixed(2)}. The look-ahead only examines a decision
              when at least two moves have a {minPrior != null ? pct(minPrior, 1) : "small"} chance or more, so it
              examined {pct(p3La.lookahead.searched_frac ?? 0, 0)} of the decisions instead of{" "}
              {pct(pubLa.lookahead.searched_frac ?? 0, 0)}. Where the network is confidently wrong, the look-ahead no
              longer gets a say, and each game still takes longer, because every network call is bigger. Section 5
              found the same thing from the other side: the look-ahead gains most from a network whose shortlist holds
              the moves it prefers, not from one that is stronger on its own. The smaller network was kept.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

function SearchSection({ step }: { step: StepFn }) {
  const t = SUMMARY.lookahead_search!;
  const base = t.variants.find((x) => x.key === "base") ?? t.variants[0];
  const halving = t.variants.find((x) => x.key === "halving");
  const tree = t.variants.find((x) => x.key === "tree");
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const before = step("distill_r1_value");
  const after = step("search");
  // The published agent: this step, section 8's (before it), or a later network with this search (section 11).
  const final = finalStep();
  const laterNet = !!final && final !== after && /^expert_r\d+_search$/.test(final.key);
  const sims = before?.lookahead?.sims ?? 16;
  return (
    <section>
      <SectionTitle
        title="10 · A deeper search"
        sub={`Two ways to make the look-ahead itself search harder, each on top of the settings of section 8. ${fmtInt(base.games)} tuning games per row, against ${t.table.map(botLabel).join(", ")}.`}
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="card overflow-x-auto p-2 sm:p-4">
          <table className="data">
            <thead>
              <tr>
                <th>Search</th>
                <th>Win rate</th>
                <th>vs before</th>
                <th>Moves changed</th>
                <th>Per game</th>
              </tr>
            </thead>
            <tbody>
              {t.variants.map((x) => (
                <tr key={x.key} className={x.key === t.chosen.key ? "font-semibold" : ""}>
                  <td>
                    {x.key === base.key ? "Current settings" : x.label}
                    {x.key === t.chosen.key && x.key !== base.key ? " (chosen)" : ""}
                  </td>
                  <td>{pct(x.win_rate, 1)}</td>
                  <td>{x.key === base.key ? "–" : pts(x.win_rate - base.win_rate)}</td>
                  <td>{x.changed_frac != null ? pct(x.changed_frac, 1) : "–"}</td>
                  <td>{ms(x)} ms</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="px-2 pb-1 pt-3 text-xs text-muted">
            The same games for every row (95% intervals about ±0.8 points; the comparison between rows is tighter).
            &quot;Moves changed&quot;: share of the agent&apos;s decisions where the look-ahead overrode the network.
          </p>
        </div>
        <div className="prose-body">
          {halving && (
            <p>
              <strong>Twice the futures for close calls</strong> (sequential halving): after the usual {sims} imagined
              futures per candidate, the network&apos;s favourite and the better half of the other candidates get{" "}
              {sims} more, and the move is chosen among them. It changed fewer moves (
              {pct(halving.changed_frac ?? 0, 1)} of decisions instead of {pct(base.changed_frac ?? 0, 1)}) and still
              gained {pts(halving.win_rate - base.win_rate)}. With {sims} futures, some overrides came from a candidate that
              happened to draw lucky dice; a second look catches many of them.
            </p>
          )}
          {tree && (
            <p>
              <strong>A tree search over its later moves</strong> did nothing ({pts(tree.win_rate - base.win_rate)}).
              In the imagined futures, the agent&apos;s own later moves were always the network&apos;s favourite. The
              tree search tries others too, picked as in AlphaZero from the network&apos;s probabilities and the
              scores found so far, and every future that reaches a position shares one network call for it. It took{" "}
              {(tree.seconds / base.seconds).toFixed(2)} times as long. Probably, two turns ahead, the agent makes few
              later decisions and the favourite is usually right there, so trying others mostly adds noise.
            </p>
          )}
          {before && after && (
            <p>
              On the evaluation games, halving takes the agent from {pct(before.win_rate)} to{" "}
              <strong>{pct(after.win_rate)}</strong> ({pts(after.win_rate - before.win_rate)}
              {after.ci_low > before.ci_high ? "; the confidence intervals separate" : ""}). A game takes {ms(after)} ms
              instead of {ms(before)}.
              {final === before && " The ten-table results on the results page were played with the settings of section 8."}
              {laterNet && " The published agent plays with this search, with the network of section 11."}
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

function ExpertSection({ step }: { step: StepFn }) {
  const runs = SUMMARY.expert!;
  const ms = (x: { seconds: number; games: number }) => Math.round((1000 * x.seconds) / x.games);
  const pub = step("distill_r1");
  const pubSearch = step("search");
  const rounds = runs
    .map((r) => {
      const n = Number(r.key.replace("expert_r", ""));
      return { run: r, n, alone: step(`expert_r${n}`), search: step(`expert_r${n}_search`) };
    })
    .filter((r) => r.search)
    .sort((a, b) => a.n - b.n);
  const r1 = rounds[0];
  if (!r1 || !pubSearch) return null;
  const rows = [
    { key: "pub", label: "Section 5's network", alone: pub, search: pubSearch },
    ...rounds.map((r) => ({ key: r.run.key, label: `After round ${r.n}`, alone: r.alone, search: r.search })),
  ];
  const best = [...rounds].sort((a, b) => b.search!.win_rate - a.search!.win_rate)[0];
  const kept = rounds.some((r) => r.search === finalStep());
  // When a round is published: whether the rounds stopped for diminishing returns, and the ten-table result.
  const last = rounds[rounds.length - 1];
  const prevOf = (r: (typeof rounds)[number]) => rounds.find((x) => x.n === r.n - 1)?.search ?? pubSearch;
  const firstGain = r1.search!.win_rate - pubSearch.win_rate;
  const lastGain = last.search!.win_rate - prevOf(last).win_rate;
  const evalRows = SUMMARY.evaluation ?? [];
  const evalMean = evalRows.length ? evalRows.reduce((a, e) => a + e.win_rate, 0) / evalRows.length : null;
  const evalMin = evalRows.length ? Math.min(...evalRows.map((e) => e.win_rate)) : null;
  const gen = r1.run.generation[0];
  const train = r1.run.history[r1.run.history.length - 1];
  // Each round's networks before and after training, on held-out decisions of that round's own games.
  const shapes = rounds
    .map((r) => {
      const sh = r.run.policy_shape;
      const b = sh?.nets.find((x) => x.key === "before");
      const a = sh?.nets.find((x) => x.key === "after");
      return sh && b && a ? { n: r.n, shape: sh, before: b, after: a } : null;
    })
    .filter((x): x is NonNullable<typeof x> => !!x);
  const shape = shapes.find((x) => x.n === r1.n)?.shape;
  const before = shapes.find((x) => x.n === r1.n)?.before;
  const after = shapes.find((x) => x.n === r1.n)?.after;
  // The strongest network without any look-ahead, to say when a round's network becomes it.
  const bestAlone = [...mainSteps()].filter((st) => !hasLookahead(st)).sort((a, b) => b.win_rate - a.win_rate)[0];
  const apart = (a: ImprovementStep, b: ImprovementStep) => {
    const gap = a.ci_low - b.ci_high;
    return gap > 0.01 ? "; the confidence intervals are far apart" : gap > 0 ? "; the confidence intervals separate" : "";
  };
  const sims = pubSearch.lookahead?.sims ?? 16;
  const lastSeat = r1.search!.seat_win_rate?.[3];
  const shapeRows: { label: string; fmt: (x: NonNullable<typeof before>) => string }[] = [
    { label: "Its favourite is the search's choice", fmt: (x) => pct(x.agree, 1) },
    { label: "... where the search overrode the old favourite", fmt: (x) => pct(x.agree_changed, 1) },
    { label: "Chance it gives the move the search switched to", fmt: (x) => pct(x.p_choice_changed, 1) },
    {
      label: `Moves with a ${shape ? pct(shape.min_prior, 1) : "0.5%"} chance or more`,
      fmt: (x) => x.candidates.toFixed(2),
    },
    { label: "Entropy (spread of its choices)", fmt: (x) => x.entropy.toFixed(2) },
  ];
  return (
    <section>
      <SectionTitle
        title="11 · Learning from the deeper search"
        sub={`Section 5 again, with the search of section 10: the network plays ${compact(gen.games)} games with that search, then learns to pick the moves it picked.`}
      />
      <div className="grid gap-4 lg:grid-cols-[1.35fr_1fr] lg:items-start">
        <div className="flex flex-col gap-4">
          <div className="card overflow-x-auto p-2 sm:p-4">
            <table className="data">
              <thead>
                <tr>
                  <th>Network</th>
                  <th>Alone</th>
                  <th>With the search</th>
                  <th>Decisions searched</th>
                  <th>Moves changed</th>
                  <th>Time per game</th>
                </tr>
              </thead>
              <tbody>
                {rows.map((r) => (
                  <tr key={r.key} className={r.search === best.search ? "font-semibold" : ""}>
                    <td>{r.label}</td>
                    <td>{r.alone ? pct(r.alone.win_rate) : "–"}</td>
                    <td>{r.search ? pct(r.search.win_rate) : "–"}</td>
                    <td>{r.search?.lookahead.searched_frac != null ? pct(r.search.lookahead.searched_frac, 0) : "–"}</td>
                    <td>{r.search?.lookahead.changed_frac != null ? pct(r.search.lookahead.changed_frac, 1) : "–"}</td>
                    <td>{r.search ? `${ms(r.search)} ms` : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="px-2 pb-1 pt-3 text-xs text-muted">
              Evaluation games, with the search of section 10. &quot;Decisions searched&quot;: share of the
              agent&apos;s decisions the look-ahead examined; &quot;moves changed&quot;: share where it overrode the
              network.
            </p>
          </div>
          {shapes.length > 0 && (
            <div className="card overflow-x-auto p-2 sm:p-4">
              <table className="data">
                <thead>
                  <tr>
                    <th>On decisions it never trained on</th>
                    {shapes.map((x) => (
                      <th key={x.n}>Round {x.n}: before → after</th>
                    ))}
                  </tr>
                </thead>
                <tbody>
                  {shapeRows.map((r) => (
                    <tr key={r.label}>
                      <td>{r.label}</td>
                      {shapes.map((x) => (
                        <td key={x.n}>
                          {r.fmt(x.before)} → {r.fmt(x.after)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="px-2 pb-1 pt-3 text-xs text-muted">
                Each round on held-out games of its own:{" "}
                {shapes
                  .map(
                    (x) =>
                      `round ${x.n}, ${fmtInt(x.shape.searched)} decisions the search examined, overriding the network's favourite on ${pct(x.shape.changed / x.shape.searched, 0)}`,
                  )
                  .join("; ")}
                .
              </p>
            </div>
          )}
        </div>
        <div className="prose-body">
          <p>
            Section 5&apos;s network played {fmtInt(gen.games)} games with the search of section 10 against all ten
            tables ({gen.hours.toFixed(1)} h). Every decision the search examined was recorded with the move it
            chose: {compact(gen.searched_rows)} of them. Then the network learned to pick those moves, while keeping
            its old choices elsewhere, as in section 5 ({r1.run.epochs} passes, {Math.round(train.minutes ?? 0)}{" "}
            minutes). Unlike section 5&apos;s second round, each round learns from its own games only.
          </p>
          {pub && r1.alone && (
            <p>
              With the search it wins <strong>{pct(r1.search!.win_rate)}</strong>, against {pct(pubSearch.win_rate)}{" "}
              for section 5&apos;s network ({pts(r1.search!.win_rate - pubSearch.win_rate)}
              {apart(r1.search!, pubSearch)}): the biggest step since the look-ahead itself.
              {lastSeat != null && lastSeat > 0.5 && (
                <>
                  {" "}Even in the last seat, which places its first settlement last, it now wins {pct(lastSeat)} of its
                  games.
                </>
              )}{" "}
              On its own the network barely changed ({pct(r1.alone.win_rate)} against {pct(pub.win_rate)}).
            </p>
          )}
          {before && after && (
            <p>
              It did not learn to predict the search. Its favourite move is the search&apos;s choice less often than
              before ({pct(after.agree, 1)} against {pct(before.agree, 1)}): where the search overrode it, the
              network can rarely tell in advance. Instead it spreads its probability. The moves the search switched
              to get a {pct(after.p_choice_changed, 0)} chance on average instead of {pct(before.p_choice_changed, 0)}
              , and more moves pass the look-ahead&apos;s threshold. So the search examines{" "}
              {pct(r1.search!.lookahead.searched_frac ?? 0, 0)} of the decisions instead of{" "}
              {pct(pubSearch.lookahead.searched_frac ?? 0, 0)}, compares more candidates with its {sims} futures each,
              and finds more moves worth changing. Section 5&apos;s first round worked the same way, and section 9
              showed the reverse: a more certain network leaves the look-ahead less to do.
            </p>
          )}
          {rounds.slice(1).map((r) => {
            const prev = rounds.find((x) => x.n === r.n - 1) ?? r1;
            const g = r.run.generation[0];
            const sh = shapes.find((x) => x.n === r.n);
            const sr = r.search!;
            const ps = prev.search!;
            return (
              <p key={r.run.key}>
                Round {r.n} repeated this from round {prev.n}&apos;s network, on {fmtInt(g.games)} new games of its own
                ({g.hours.toFixed(1)} h). With the search it wins <strong>{pct(sr.win_rate)}</strong> (
                {pts(sr.win_rate - ps.win_rate)}
                {apart(sr, ps)})
                {sr.win_rate - ps.win_rate < r1.search!.win_rate - pubSearch.win_rate ? ", a smaller step than round 1" : ""}
                .
                {sh && (
                  <>
                    {" "}Its probabilities spread again ({sh.before.candidates.toFixed(1)} moves above the threshold
                    before, {sh.after.candidates.toFixed(1)} after), so the search examines{" "}
                    {pct(sr.lookahead.searched_frac ?? 0, 0)} of the decisions and a game takes {ms(sr)} ms instead of{" "}
                    {ms(ps)}.
                  </>
                )}
                {r.alone && r.alone === bestAlone && (
                  <> On its own it is now the strongest network so far ({pct(r.alone.win_rate)}).</>
                )}
              </p>
            );
          })}
          {rounds.length === 1 && (
            <p>Round 2 repeats this from round 1&apos;s network, on new games.</p>
          )}
          {kept && last && last.n > 1 && lastGain < firstGain && (
            <p>
              The rounds stop there: each one gained less than the one before, and each made the search examine more
              decisions, so games got slower ({ms(pubSearch)} ms before round 1, {ms(last.search!)} ms after round{" "}
              {last.n}).
            </p>
          )}
          {kept && evalMean != null && (
            <p>
              Round {best.n}&apos;s network, with this search, is the published agent. On all ten tables of the{" "}
              <Link href="/results/">results page</Link> it wins <strong>{pct(evalMean)}</strong> of its games on
              average{evalMin != null && evalMin > 0.5 ? `, and more than half at every table (${pct(evalMin)} at its hardest)` : ""}.
            </p>
          )}
          {!kept && (
            <p className="text-sm text-muted">
              The ten-table results on the results page were played with the network and settings of section 8;
              round {best.n}&apos;s network, with the search, will be evaluated there next.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
