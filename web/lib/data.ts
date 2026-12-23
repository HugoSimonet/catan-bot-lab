// Build-time data. Both files are produced by `python -m catanbot.export_web`.
import summaryJson from "@/data/summary.json";
import replayIndexJson from "@/public/data/replays/index.json";

import type { ReplayMeta, Summary } from "./types";

export const SUMMARY = summaryJson as unknown as Summary;
export const REPLAYS = replayIndexJson as unknown as ReplayMeta[];

export const FEATURED: ReplayMeta | undefined = REPLAYS.find((r) => r.featured) ?? REPLAYS[0];

/** Best (highest win-rate) strategy bots in the main tournament, excluding baselines. */
export function strategyRows() {
  return SUMMARY.tournament.bots.filter((b) => b.bot !== "random" && b.bot !== "greedy");
}

/** The improvement steps, without the side experiments (ablations). */
export function mainSteps() {
  return (SUMMARY.improvements?.steps ?? []).filter((st) => !st.ablation);
}

/** Look-ahead settings that decide which moves are played (the rest are statistics). */
const LA_SETTINGS = [
  "k", "sims", "threshold", "min_prior", "margin", "opponent", "horizon", "turns",
  "setup_k", "setup_sims", "setup_min_prior", "setup_turns", "past_setup", "value_net",
  "tree", "tree_c", "tree_fpu", "tree_wave", "halving",
] as const;

/** Values of settings that older results don't record. */
const LA_DEFAULTS: Partial<Record<(typeof LA_SETTINGS)[number], unknown>> = {
  turns: 1, past_setup: false, tree: false, tree_c: 1.0, tree_fpu: 0.1, tree_wave: 8, halving: 0,
};

const laSetting = (la: Record<string, unknown>, k: (typeof LA_SETTINGS)[number]) => la[k] ?? LA_DEFAULTS[k] ?? null;

/** The published agent's step: same network and look-ahead settings as the final evaluation, else the best. */
export function finalStep() {
  const steps = mainSteps();
  const ev = SUMMARY.evaluation?.[0];
  const sameLookahead = (la: Record<string, unknown> | undefined) =>
    ev?.lookahead
      ? la?.searched_frac != null &&
        LA_SETTINGS.every((k) => laSetting(la, k) === laSetting(ev.lookahead as Record<string, unknown>, k))
      : la?.searched_frac == null;
  const played = ev?.checkpoint
    ? steps.find((st) => st.checkpoint === ev.checkpoint && sameLookahead(st.lookahead as Record<string, unknown>))
    : undefined;
  return played ?? [...steps].sort((a, b) => b.win_rate - a.win_rate)[0];
}
