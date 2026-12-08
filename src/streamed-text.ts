/**
 * The text and thinking of an assistant message that streamed live as
 * deltas, and what its consolidated message adds to them. Shared by the v1
 * core and the v2 core.
 */
import type { SDKPartialAssistantMessage } from "@anthropic-ai/claude-agent-sdk";

/** Text or thinking that streamed live as deltas, accumulated per block. */
export type StreamedBlock = { index: number; type: "text" | "thinking"; text: string };

/**
 * Records the text or thinking that `event` streamed in `streamedBlocks`.
 * Contiguous deltas of the same block (same index and type) extend the
 * current entry; anything else opens a new one. Other events change nothing.
 */
export function recordStreamedDelta(
  streamedBlocks: StreamedBlock[],
  event: SDKPartialAssistantMessage["event"],
): void {
  if (event.type !== "content_block_delta") return;
  const delta = event.delta;
  const chunk =
    delta.type === "text_delta"
      ? { type: "text" as const, text: delta.text }
      : delta.type === "thinking_delta"
        ? { type: "thinking" as const, text: delta.thinking }
        : undefined;
  // Skip empty deltas (some gateways emit empty thinking chunks — #793):
  // appending "" is a no-op, but pushing a "" entry would create a block the
  // `text.length > 0` guard of `unstreamedRemainder` can never consume,
  // stalling the diff cursor and re-emitting the next block as a duplicate.
  if (!chunk?.text) return;
  const last = streamedBlocks[streamedBlocks.length - 1];
  if (last && last.index === event.index && last.type === chunk.type) {
    last.text += chunk.text;
  } else {
    streamedBlocks.push({ index: event.index, type: chunk.type, text: chunk.text });
  }
}

/**
 * The blocks of a consolidated assistant message without the text that
 * already streamed as deltas.
 *
 * Each assembled text/thinking block is diffed against the streamed blocks in
 * document order: nothing is left if it streamed in full (the common case),
 * the whole block if it never streamed (a non-streaming gateway), and just the
 * tail if the stream was cut short mid-block. Matching on content rather than
 * the message id keeps the dedupe robust for gateways without a stable id.
 * Tool-use and other blocks pass through untouched.
 *
 * Nothing is left either of a block that ends with its streamed text. Claude
 * Code puts the `displayContent` of a `MessageDisplay` hook in the
 * consolidated message, but the deltas carry the model's text. A timestamp
 * plugin that streams "Done." thus consolidates "[11:05:31 +13s] Done.". The
 * hook's text is display-only, so it does not reach the client.
 */
export function unstreamedRemainder<Block extends { type: string }>(
  blocks: Block[],
  streamedBlocks: StreamedBlock[],
): Block[] {
  const kept: Block[] = [];
  let streamPos = 0;
  for (const item of blocks) {
    if (item.type !== "text" && item.type !== "thinking") {
      kept.push(item);
      continue;
    }
    const block = item as Block & { text?: string; thinking?: string };
    const full = (item.type === "text" ? block.text : block.thinking) ?? "";
    // Empty assembled blocks carry nothing: drop them.
    if (full.length === 0) continue;
    // A streamed block of the same type that starts this one (a cut-short
    // stream) or ends it (a MessageDisplay hook's text before it) was already
    // delivered, at least partly. A non-empty streamed text is required so an
    // empty or aborted streamed block does not swallow it.
    const streamed = streamedBlocks[streamPos];
    const delivered =
      streamed && streamed.type === item.type && streamed.text.length > 0
        ? deliveredLength(full, streamed.text)
        : undefined;
    if (delivered !== undefined) {
      streamPos++;
      const remainder = full.slice(delivered);
      if (remainder.length === 0) continue;
      kept.push({ ...item, [item.type === "text" ? "text" : "thinking"]: remainder });
      continue;
    }
    kept.push(item);
  }
  return kept;
}

/**
 * How much of the assembled text `full` the client already has from the
 * streamed text `streamed`: up to the end of `streamed` when `full` starts
 * with it, all of `full` when `full` ends with it, otherwise `undefined`.
 */
function deliveredLength(full: string, streamed: string): number | undefined {
  if (full.startsWith(streamed)) return streamed.length;
  if (full.endsWith(streamed)) return full.length;
  return undefined;
}
