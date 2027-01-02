// Makes Content/MossWebCheckData.js, needed again when Strict changes what its WebGPU shaders read (then the page says
// on every computer that the graphics chip calculates wrong). Serve a folder made by MossWebPublish.ps1 -Target, start a Chrome with a good
// graphics card and --remote-debugging-port, then: node MossWebCheckData.mjs <port> <address of MossWeb.html>
// It makes one 480 x 848 picture, keeps the largest call of every shader (its lists only by kind and size) and
// calculates the results again with the plain 32 bit shaders and generated numbers.
import { readFileSync, writeFileSync } from "fs";
import { gzipSync } from "zlib";
const [, , port, address] = process.argv;
const page = await (await fetch(`http://127.0.0.1:${port}/json/new?about:blank`, { method: "PUT" })).json();
const socket = new WebSocket(page.webSocketDebuggerUrl), waiting = new Map();
await new Promise((resolve, reject) => { socket.onopen = resolve; socket.onerror = reject; });
socket.onmessage = event => {
	const message = JSON.parse(event.data);
	waiting.get(message.id)?.(message.error ? { error: message.error } : message.result);
	waiting.delete(message.id);
};
let next = 0;
const ask = (method, params) => new Promise(resolve => { waiting.set(++next, resolve); socket.send(JSON.stringify({ id: next, method, params })); });
const evaluate = async expression => {
	const answer = await ask("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
	if (answer.error || answer.exceptionDetails) throw new Error(JSON.stringify(answer.error || answer.exceptionDetails).slice(0, 1000));
	return answer.result.value;
};
// runs in the page before its program
const recorder = () => {
	const best = new Map(), waits = [], device = GPUDevice.prototype, encoder = GPUCommandEncoder.prototype;
	const create = device.createBuffer, shader = device.createShaderModule, pipe = device.createComputePipelineAsync, group = device.createBindGroup;
	const finish = encoder.finish, begin = encoder.beginComputePass, submit = GPUQueue.prototype.submit;
	device.createBuffer = function (wanted) { return create.call(this, wanted.usage & 3 ? wanted : { ...wanted, usage: wanted.usage | 12 }); };
	device.createShaderModule = function (wanted) { const made = shader.call(this, wanted); made.code = wanted.code; window.recorded = this; return made; };
	device.createComputePipelineAsync = async function (wanted) { const made = await pipe.call(this, wanted); made.code = wanted.compute.module.code; return made; };
	device.createBindGroup = function (wanted) { const made = group.call(this, wanted); made.entries = wanted.entries; return made; };
	encoder.finish = function (wanted) { const made = finish.call(this, wanted); made.waiting = this.waiting; return made; };
	GPUQueue.prototype.submit = function (list) { submit.call(this, list); [...list].forEach(buffer => buffer.waiting?.forEach(resolve => resolve())); };
	const named = code => Object.keys(Module.strictShaders).find(name => mossCheck.withItem(Module.strictShaders[name]) === code);
	const names = new Map();
	const size = numbers => { let sum = 0; for (const number of numbers) sum += Math.min(1e12, number * number || 0); return Number(Math.sqrt(sum / numbers.length).toPrecision(4)); };
	const described = (name, binding, words, places) => {
		if (words.length <= 1024) return { binding, words: words.length, kept: [...words] };
		const floats = new Float32Array(words.buffer), whole = words.length;
		if (name.startsWith("strict_eights") && binding > 4) {
			const codes = binding === 5 ? places[9] * places[11] : places[13] * (places[7] >>> 2);
			return { binding, words: whole, parts: [[0, codes, 2, 1], [codes, whole, 0, size(floats.subarray(codes))]] };
		}
		const halves = new Uint32Array(whole * 2);
		words.forEach((word, at) => { halves[2 * at] = word << 16; halves[2 * at + 1] = word & 0xffff0000; });
		const pairs = new Float32Array(halves.buffer), isPairs = words.some(word => word & 65535) && pairs.every(Number.isFinite) && size(pairs) < 1e5;
		const large = size(isPairs ? pairs : floats);
		return { binding, words: whole, parts: [[0, whole, isPairs ? 1 : 0, large > 1e4 ? 3 : large]] };
	};
	encoder.beginComputePass = function (wanted) {
		const owner = this;
		let pass = begin.call(owner, wanted), pipeline, bound, offsets;
		return {
			setPipeline: value => { pipeline = value; pass.setPipeline(value); },
			setBindGroup: (index, value, from) => { bound = value; offsets = from; pass.setBindGroup(index, value, from); },
			end: () => pass.end(),
			dispatchWorkgroups: (x, y = 1, z = 1) => {
				pass.dispatchWorkgroups(x, y, z);
				if (!offsets) return;
				const { code } = pipeline;
				if (!names.has(code)) names.set(code, named(code) || "");
				const parts = bound.entries.map(({ binding, resource }) => {
					const buffer = resource.buffer || resource, offset = (resource.offset || 0) + (binding === 4 ? offsets[0] : 0);
					return { binding, buffer, offset, size: Math.ceil((resource.size ?? buffer.size - offset) / 4) * 4 };
				});
				const total = parts.reduce((sum, part) => sum + part.size, 0) + x * y * 4;
				if (offsets[0] || total > 400e6 || total <= (best.get(code)?.total || 0)) return;
				const entry = { total, name: names.get(code), code, groups: [x, y, z], result: parts.find(part => !part.binding).size / 4 };
				best.set(code, entry);
				pass.end();
				const copies = parts.filter(part => part.binding).map(part => {
					const copy = create.call(recorded, { size: part.size, usage: 9 });
					owner.copyBufferToBuffer(part.buffer, part.offset, copy, 0, part.size);
					return [part.binding, copy];
				});
				pass = begin.call(owner, wanted);
				pass.setPipeline(pipeline);
				pass.setBindGroup(0, bound, offsets);
				waits.push(new Promise(resolve => (owner.waiting ||= []).push(resolve)).then(async () => {
					const lists = new Map();
					for (const [binding, copy] of copies) { await copy.mapAsync(1); lists.set(binding, new Uint32Array(copy.getMappedRange().slice(0))); copy.destroy(); }
					if (best.get(code) !== entry) return;
					entry.splits = lists.get(4)[1];
					entry.inputs = [...lists].filter(([binding]) => binding !== 4).map(([binding, words]) => described(entry.name, binding, words, lists.get(2)));
				}));
			}
		};
	};
	window.recordedCases = async () => {
		await Promise.all(waits);
		return [...best.values()].map(({ name, code, groups, splits, result, inputs }) => {
			const isOwn = name.startsWith("strict_"), isPacked = name.endsWith("_p17"), base = isOwn ? name.replace(/(32|64)?(_f16)?(_sg)?(_p17)?$/, "") : name || "unnamed";
			const kind = name.startsWith("strict_quantized") ? 2 : isPacked ? 1 : 0;
			return { base, isPacked, kind, groups, splits, result, inputs, ...isOwn ? {} : { code } };
		});
	};
};
const calculated = async () => {
	const cases = await recordedCases(), gpu = await mossCheck.opened();
	for (const item of cases) {
		const key = item.isPacked ? item.base + "_p17" : item.base, places = new Uint32Array(item.inputs.find(input => input.binding === 2).kept);
		const groups = !item.code && (Module.strictKernelGroups[key] || Module.strictKernelGroups[item.base]);
		const words = await mossCheck.calculated(gpu, item, item.code || mossCheck.withItem(Module.strictShaders[key]), groups && groups(places));
		const { samples, square } = mossCheck.measured(words, item);
		item.samples = samples.map(number => Number(number.toPrecision(5)));
		item.square = Number(square.toPrecision(6));
	}
	gpu.device.destroy();
	const result = await mossCheck.run(cases, () => {});
	return JSON.stringify({ cases, line: mossCheck.line(result), apart: Object.entries(result.apart).filter(([, value]) => !(value < 0.002)) });
};
const check = readFileSync("Content/MossWebCheck.js", "utf8");
await ask("Page.enable");
await ask("Page.addScriptToEvaluateOnNewDocument", { source: `${check}; (${recorder})();` });
await ask("Page.navigate", { url: address });
await evaluate(`new Promise(resolve => setInterval(() => { if (!document.getElementById("start")?.disabled || /Failed/.test(document.getElementById("start")?.textContent)) resolve(); }, 300))`);
await evaluate(`prompt.value = "a red fox in a snowy forest at dawn, photo"; seed.value = 7; size.value = "480 848"; quality.value = "fastest2steps"; start.disabled = false; start.click()`);
await evaluate("new Promise(resolve => setInterval(() => began.isRunning || resolve(), 500))");
const { cases, line, apart } = JSON.parse(await evaluate(`(${calculated})()`));
const packed = gzipSync(JSON.stringify(cases), { level: 9 }).toString("base64");
writeFileSync("Content/MossWebCheckData.js", "// the calls of MossWebCheck.js and their results with 32 bit floats, made by MossWebCheckData.mjs: gzip of JSON\n" +
	`window.mossCheckData = "${packed}";\n`);
console.log(cases.length + " calls, " + packed.length + " bytes, " + line, apart);
await ask("Page.close");
process.exit(0);
