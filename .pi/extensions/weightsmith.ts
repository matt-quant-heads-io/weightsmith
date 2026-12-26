/**
 * weightsmith: tools for weight-space programming inside the pi harness.
 *
 * The agent never trains anything. It writes small Python programs that set
 * weights, then measures the result like a scientist: evals, per-byte probes,
 * logit lens, attention maps and weight heatmaps. Each tool shells out to the
 * Python lab in ../../wsp (python -m wsp.lab ...).
 */

import { readFile, writeFile, mkdir } from "node:fs/promises";
import { join, resolve } from "node:path";
import { Type } from "typebox";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PY = process.env.WSP_PYTHON ?? "python3";

export default function (pi: ExtensionAPI) {
	const hasGradients = Boolean(process.env.WSP_GRADIENTS_DIR);
	// Commits must be serial: each program builds on the previous version's weights.
	let applyQueue: Promise<unknown> = Promise.resolve();
	async function lab(args: string[], cwd: string, signal?: AbortSignal, timeout = 900_000) {
		const r = await pi.exec(PY, ["-m", "wsp.lab", ...args], { cwd, signal, timeout });
		const out = (r.stdout + (r.stderr ? `\n${r.stderr}` : "")).trim();
		return { ok: r.code === 0, text: out.length > 60_000 ? out.slice(0, 60_000) + "\n...[truncated]" : out };
	}

	const text = (t: string, details: Record<string, unknown> = {}) => ({
		content: [{ type: "text" as const, text: t }],
		details,
	});

	pi.registerTool({
		name: "wsp_info",
		label: "Model info",
		description:
			"Show the model config and every parameter: name, shape, nonzero count, max |w|, Frobenius norm. " +
			"Weights are applied as x @ W (rows = input features). Optional regex filter on names, e.g. 'L0\\.' or 'head'.",
		promptSnippet: "Inspect the architecture and parameter table",
		parameters: Type.Object({ filter: Type.Optional(Type.String()) }),
		async execute(_id, p, signal, _u, ctx) {
			const r = await lab(["info", ...(p.filter ? ["--filter", p.filter] : [])], ctx.cwd, signal);
			return text(r.text);
		},
	});

	if (hasGradients) {
		pi.registerTool({
			name: "wsp_gradients",
			label: "Training gradients",
			description:
				"During a coach pause, inspect one matrix's training gradient norm, RMS and a window of values. " +
				"Names and axes match W. The snapshot is from the last training batch before the optimizer update " +
				"and stays fixed across edits. Use lib.gradients[name] in wsp_apply to read the full matrix locally.",
			promptSnippet: "Inspect a slice of the most recent training gradient at a coach pause",
			parameters: Type.Object({
				name: Type.String({ description: "Weight name from wsp_info, e.g. L2.wq" }),
				row: Type.Optional(Type.Integer({ minimum: 0, description: "First row, zero-based" })),
				col: Type.Optional(Type.Integer({ minimum: 0, description: "First column, zero-based" })),
				rows: Type.Optional(Type.Integer({ minimum: 1, maximum: 16 })),
				cols: Type.Optional(Type.Integer({ minimum: 1, maximum: 16 })),
			}),
			async execute(_id, p, signal, _u, ctx) {
				const args = ["gradients", p.name, "--row", String(p.row ?? 0), "--col", String(p.col ?? 0),
					"--rows", String(p.rows ?? 4), "--cols", String(p.cols ?? 8)];
				const r = await lab(args, ctx.cwd, signal);
				return text(r.text, { ok: r.ok });
			},
		});
	}

	pi.registerTool({
		name: "wsp_apply",
		label: "Apply weight program",
		description:
			"Run a Python weight program on the current weights and commit it as the next version. " +
			"The code must define `def program(W, cfg, lib):` and edit W in place (W maps parameter name -> numpy float32 array; " +
			"cfg has n_layer, d_model, n_head, d_head, d_mlp, ctx, pos_emb, rope, norm, act, qk_norm, bias; lib has BOS, VOCAB, b(ch)->byte, " +
			"bytes_of(str), logit(p), rng(seed), layer(i)->'Li.', head_slice(h)). Programs compose: each one starts from the " +
			"previous version's weights. Allowed imports: numpy, math, itertools, functools, collections, string, re, unicodedata. " +
			(hasGradients
				? "Only at training pauses, lib.gradients[name] gives the frozen, read-only training gradient in W[name] layout. "
				: "No gradients are available to programs. ") +
			"Do not compute gradients, use optimiser libraries, fit weights with solvers, read files or access the network. " +
			"Returns the new dev bits/byte and the change. A rejected program changes nothing.",
		promptSnippet: "Commit a Python program that sets weights; returns the new dev bits/byte",
		parameters: Type.Object({
			code: Type.String({ description: "Full Python source defining program(W, cfg, lib)" }),
			message: Type.String({ description: "One line: what this program builds and why" }),
		}),
		async execute(id, p, signal, _u, ctx) {
			const dir = resolve(ctx.cwd, process.env.WSP_ROOT || ".", "lab", "pending");
			await mkdir(dir, { recursive: true });
			const f = join(dir, `${id.replace(/[^A-Za-z0-9_-]/g, "_")}.py`);
			await writeFile(f, p.code);
			const run = applyQueue.then(() => lab(["apply", f, "-m", p.message], ctx.cwd, signal));
			applyQueue = run.catch(() => undefined);
			const r = await run;
			return text(r.text, { ok: r.ok });
		},
	});

	pi.registerTool({
		name: "wsp_eval",
		label: "Evaluate",
		description:
			"Bits per byte on held-out enwik8 text, with a breakdown of where the loss goes by byte class " +
			"(lowercase, uppercase, digits, spaces, markup, UTF-8...) and the reference table (gzip 2.82 ... Loch Ericht 1.54). " +
			"split 'dev' (default, 512 KB unless bytes is set) is for iterating; 'test' is the last 5 MB, the final exam, slow.",
		promptSnippet: "Measure bits/byte and where the loss goes",
		parameters: Type.Object({
			split: Type.Optional(Type.Union([Type.Literal("dev"), Type.Literal("test")])),
			bytes: Type.Optional(Type.Integer({ minimum: 4096 })),
		}),
		async execute(_id, p, signal, _u, ctx) {
			const args = ["eval", "--split", p.split ?? "dev", ...(p.bytes ? ["--bytes", String(p.bytes)] : [])];
			return text((await lab(args, ctx.cwd, signal, 3_600_000)).text);
		},
	});

	pi.registerTool({
		name: "wsp_probe",
		label: "Probe text",
		description:
			"Run the model on your own text. For every byte: the bits it cost and the top-k predictions with probabilities. " +
			"Use it to test a circuit on a crafted input.",
		promptSnippet: "Per-byte loss and top predictions on a custom string",
		parameters: Type.Object({
			text: Type.String(),
			top: Type.Optional(Type.Integer({ minimum: 1, maximum: 20 })),
		}),
		async execute(_id, p, signal, _u, ctx) {
			return text((await lab(["probe", p.text, "--top", String(p.top ?? 5)], ctx.cwd, signal)).text);
		},
	});

	pi.registerTool({
		name: "wsp_lens",
		label: "Logit lens + attention",
		description:
			"At one position of a text: unembed the residual stream after every layer (logit lens), show |attn out| and |mlp out| " +
			"per layer, and the top source positions each head attends to. pos defaults to the end of the text (predicting the next byte). " +
			"Input position t holds byte t-1 (position 0 is BOS) and predicts byte t.",
		promptSnippet: "Layer-by-layer view of one prediction",
		parameters: Type.Object({ text: Type.String(), pos: Type.Optional(Type.Integer({ minimum: 0 })) }),
		async execute(_id, p, signal, _u, ctx) {
			const args = ["lens", p.text, ...(p.pos !== undefined ? ["--pos", String(p.pos)] : [])];
			return text((await lab(args, ctx.cwd, signal)).text);
		},
	});

	pi.registerTool({
		name: "wsp_plot",
		label: "Plot",
		description:
			"Render a picture and look at it. kind 'attn': attention pattern of (layer, head) on text. " +
			"kind 'weights': heatmap of parameter `name` (optionally the first rows/cols). kind 'loss': bits per byte along text.",
		promptSnippet: "See attention maps, weight heatmaps and per-byte loss as images",
		parameters: Type.Object({
			kind: Type.Union([Type.Literal("attn"), Type.Literal("weights"), Type.Literal("loss")]),
			text: Type.Optional(Type.String()),
			layer: Type.Optional(Type.Integer({ minimum: 0 })),
			head: Type.Optional(Type.Integer({ minimum: 0 })),
			name: Type.Optional(Type.String()),
			rows: Type.Optional(Type.Integer({ minimum: 1 })),
			cols: Type.Optional(Type.Integer({ minimum: 1 })),
		}),
		async execute(_id, p, signal, _u, ctx) {
			const args = ["plot", p.kind, "--text", p.text ?? "", "--layer", String(p.layer ?? 0), "--head", String(p.head ?? 0),
				"--name", p.name ?? "emb", ...(p.rows ? ["--rows", String(p.rows)] : []), ...(p.cols ? ["--cols", String(p.cols)] : [])];
			const r = await lab(args, ctx.cwd, signal);
			if (!r.ok) return text(r.text, { ok: false });
			const path = r.text.split("\n").pop()!.trim();
			const data = (await readFile(resolve(ctx.cwd, path))).toString("base64");
			return {
				content: [
					{ type: "text" as const, text: `plot saved to ${path}` },
					{ type: "image" as const, data, mimeType: "image/png" },
				],
				details: { path },
			};
		},
	});

	pi.registerTool({
		name: "wsp_peek",
		label: "Read dev text",
		description:
			"Read a window of the dev split as text, to see what Wikipedia XML/markup looks like. Reading is allowed; " +
			"counting statistics from it to set weights is not.",
		parameters: Type.Object({
			offset: Type.Optional(Type.Integer({ minimum: 0 })),
			bytes: Type.Optional(Type.Integer({ minimum: 1, maximum: 8000 })),
		}),
		async execute(_id, p, signal, _u, ctx) {
			const args = ["peek", "--offset", String(p.offset ?? 0), "--bytes", String(p.bytes ?? 1500)];
			return text((await lab(args, ctx.cwd, signal)).text);
		},
	});

	pi.registerTool({
		name: "wsp_history",
		label: "History",
		description: "List every committed version with its program file, message and dev bits/byte.",
		parameters: Type.Object({}),
		async execute(_id, _p, signal, _u, ctx) {
			return text((await lab(["history"], ctx.cwd, signal)).text);
		},
	});

	pi.registerTool({
		name: "wsp_revert",
		label: "Revert",
		description: "Restore the weights of an earlier version; later programs move to programs/_reverted/.",
		parameters: Type.Object({ version: Type.Integer({ minimum: 0 }) }),
		async execute(_id, p, signal, _u, ctx) {
			return text((await lab(["revert", String(p.version)], ctx.cwd, signal)).text);
		},
	});
}
