// Calculates known numbers with every shader Moss uses, in the sizes of a 480 x 848 picture, before anything big is
// downloaded. A shader that is wrong on a graphics chip is replaced by a simpler version that is right there: without
// subgroups, without 16 bit floats, with less workgroup memory, or with workgroup memory of single numbers (a write to
// one number of a vector may write the whole vector, WGSL allows that). MossWebCheckData.js has the calls and results.
window.mossCheck = (() => {
	const block = 65521, part = 1 << 18, limit = 0.01;
	// kind: 0 32 bit floats, 1 pairs of bfloat16, 2 whole words (4 or 8 bit codes)
	const tiles = {};
	const generated = (kind, size, seed) => tiles[kind + " " + size + " " + seed] ||= tiled(kind, size, seed);
	const tiled = (kind, size, seed) => {
		const words = new Uint32Array(block), floats = new Float32Array(words.buffer), one = new Float32Array(1), bits = new Uint32Array(one.buffer);
		let state = 2654435769 * (seed + 1) >>> 0;
		const next = () => { state = (Math.imul(state, 1664525) + 1013904223) >>> 0; return state; };
		// some numbers are much larger, as in a picture: a largest number of only some lanes has to be noticed
		const number = () => (next() / 2147483648 - 1) * size * ((next() >>> 8) % 1501 ? 1.732 : 7);
		for (let at = 0; at < block; at++)
			if (kind === 0) floats[at] = number();
			else if (kind === 1) {
				one[0] = number();
				const low = bits[0] >>> 16;
				one[0] = number();
				words[at] = (bits[0] & 0xffff0000 | low) >>> 0;
			} else words[at] = (next() >>> 16 | next() & 0xffff0000) >>> 0;
		return words;
	};
	// workgroup lists of vectors as lists of 4 numbers: whole vectors are read and written number by number
	const single = code => {
		const helpers = [];
		code = code.replace(/var<workgroup> (\w+): array<vec4<(\w+)>, (\d+)>;/g, (all, name, type, count) => {
			helpers.push([name, type]);
			return "var<workgroup> " + name + ": array<array<" + type + ", 4>, " + count + ">;";
		});
		for (const [name, type] of helpers) {
			let from = 0, found;
			const search = new RegExp("\\b" + name + "\\[", "g");
			while ((search.lastIndex = from, found = search.exec(code))) {
				const open = found.index + name.length;
				let close = open, depth = 0;
				do { depth += code[close] === "[" ? 1 : code[close] === "]" ? -1 : 0; close++; } while (depth);
				const index = code.slice(open + 1, close - 1), rest = code.slice(close);
				if (rest[0] === "[") { from = open + 1; continue; }
				const isWritten = /^ = /.test(rest), end = rest.indexOf(";");
				code = code.slice(0, found.index) + (isWritten ? name + "Set(" + index + ", " + rest.slice(3, end) + ")" + rest.slice(end) : name + "Get(" + index + ")" + rest);
				from = found.index + name.length + 4;
			}
			code = code.replace("@compute", "fn " + name + "Get(at: u32) -> vec4<" + type + "> { return vec4<" + type + ">(" + name + "[at][0], " + name + "[at][1], " +
				name + "[at][2], " + name + "[at][3]); }\nfn " + name + "Set(at: u32, value: vec4<" + type + ">) {\n\t" + name + "[at][0] = value.x; " +
				name + "[at][1] = value.y; " + name + "[at][2] = value.z; " + name + "[at][3] = value.w;\n}\n@compute");
		}
		return code;
	};
	const types = ["storage", "read-only-storage", "read-only-storage", "storage", "uniform", "read-only-storage", "read-only-storage", "read-only-storage", "read-only-storage"];
	const opened = async () => {
		const adapter = await navigator.gpu.requestAdapter(), limits = adapter.limits;
		const device = await adapter.requestDevice({
			requiredFeatures: ["shader-f16", "subgroups"].filter(feature => adapter.features.has(feature)),
			requiredLimits: { maxStorageBufferBindingSize: limits.maxStorageBufferBindingSize, maxBufferSize: limits.maxBufferSize,
				maxComputeWorkgroupStorageSize: limits.maxComputeWorkgroupStorageSize }
		});
		const layout = device.createBindGroupLayout({ entries: types.map((type, binding) => ({ binding, visibility: 4, buffer: { type } })) });
		return { adapter, device, layout, pipelines: new Map() };
	};
	const withItem = code => {
		const enabled = (code.match(/^(enable\s+[\w-]+;\s*)+/) || [""])[0];
		return enabled + Module["strictItem"] + code.slice(enabled.length);
	};
	const compiled = ({ device, layout, pipelines }, code) => {
		if (!pipelines.has(code)) {
			pipelines.set(code, device.createComputePipelineAsync({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }),
				compute: { module: device.createShaderModule({ code }), entryPoint: "main" } }));
			pipelines.get(code).catch(() => {});
		}
		return pipelines.get(code);
	};
	// the first and last quarter million words of what the shader writes for the inputs of a case
	const calculated = async (gpu, item, code, groups) => {
		const { device, layout } = gpu, buffers = [], entries = [];
		const made = (size, usage) => { const buffer = device.createBuffer({ size, usage }); buffers.push(buffer); return buffer; };
		device.pushErrorScope("validation");
		device.pushErrorScope("out-of-memory");
		try {
			const pipeline = await compiled(gpu, code);
			let seed = 0;
			for (const input of item.inputs) {
				if (input.binding === 4) continue;
				const buffer = made(input.words * 4, 128 | 8);
				if (input.kept) device.queue.writeBuffer(buffer, 0, new Uint32Array(input.kept));
				else for (const [from, to, kind, size] of input.parts) {
					const words = generated(kind, size, seed++);
					for (let at = from; at < to; at += block) device.queue.writeBuffer(buffer, at * 4, words, 0, Math.min(block, to - at));
				}
				entries.push({ binding: input.binding, resource: { buffer } });
			}
			const output = made(item.result * 4, 128 | 4), isLong = item.result > 2 * part, count = isLong ? 2 * part : item.result;
			const copy = made(count * 4, 1 | 8), [all, most, splits] = groups || [item.groups[0] * item.groups[1]];
			entries.push({ binding: 0, resource: { buffer: output } });
			for (let first = 0; first < all; first += most || all) {
				const work = made(8, 64 | 8), now = Math.min(most || all, all - first), encoder = device.createCommandEncoder(), pass = encoder.beginComputePass();
				device.queue.writeBuffer(work, 0, new Uint32Array([first, splits || item.splits]));
				pass.setPipeline(pipeline);
				pass.setBindGroup(0, device.createBindGroup({ layout, entries: entries.concat({ binding: 4, resource: { buffer: work } }) }));
				if (now > 65535) pass.dispatchWorkgroups(65535, Math.ceil(now / 65535)); else pass.dispatchWorkgroups(now);
				pass.end();
				if (first + now >= all) {
					encoder.copyBufferToBuffer(output, 0, copy, 0, isLong ? part * 4 : count * 4);
					if (isLong) encoder.copyBufferToBuffer(output, (item.result - part) * 4, copy, part * 4, part * 4);
				}
				device.queue.submit([encoder.finish()]);
			}
			await copy.mapAsync(1);
			return new Uint32Array(copy.getMappedRange().slice(0));
		} finally {
			const errors = [await device.popErrorScope(), await device.popErrorScope()].filter(Boolean);
			buffers.forEach(buffer => buffer.destroy());
			if (errors.length) throw new Error(errors[0].message);
		}
	};
	const numbersOf = (words, kind) => {
		if (kind === 0) return new Float32Array(words.buffer, words.byteOffset, words.length);
		if (kind === 2) return new Int8Array(words.buffer, words.byteOffset, words.length * 4);
		const pairs = new Uint32Array(words.length * 2);
		words.forEach((word, at) => { pairs[2 * at] = word << 16; pairs[2 * at + 1] = word & 0xffff0000; });
		return new Float32Array(pairs.buffer);
	};
	// samples spread over the output and the mean square of all of it
	const measured = (words, item) => {
		const numbers = numbersOf(words, item.kind), samples = [], step = Math.max(1, Math.floor(numbers.length / 97));
		let square = 0;
		for (let at = 0; at < numbers.length; at++) square += numbers[at] * numbers[at];
		for (let at = 0, index = 0; index < 97 && at < numbers.length; index++, at = (index * step + index * 7 % step) % numbers.length) samples.push(numbers[at]);
		return { samples, square: square / numbers.length };
	};
	const difference = (now, item) => {
		const size = Math.sqrt(item.square) || 1, most = Math.sqrt(now.samples.reduce((sum, value, at) => sum + (value - item.samples[at]) ** 2, 0) / now.samples.length) / size;
		const apart = Math.max(most, Math.abs(Math.sqrt(now.square) - Math.sqrt(item.square)) / size);
		return Number.isFinite(apart) ? apart : 9;
	};
	const maps = ["strictLarger", "strictHalf", "strictSubgroups"];
	// the version the runtime takes for a shader, and the maps it found it in
	const taken = (base, gpu, without = []) => {
		const can = { strictLarger: gpu.device.limits.maxComputeWorkgroupStorageSize >= 32768, strictHalf: gpu.device.features.has("shader-f16"),
			strictSubgroups: gpu.device.features.has("subgroups") && (gpu.device.adapterInfo?.subgroupMinSize ?? 4) >= 4 };
		let name = base;
		const used = [];
		for (const map of maps) {
			const next = can[map] && !without.includes(map) && (Module[map] || {})[name];
			if (next) { used.push([map, name]); name = next; }
		}
		return { name, used };
	};
	const tried = async (gpu, item, name, isSingle) => {
		const key = item.isPacked ? name + "_p17" : name, source = Module["strictShaders"][key];
		const groups = Module["strictKernelGroups"]?.[key] || Module["strictKernelGroups"]?.[name];
		const places = new Uint32Array(item.inputs.find(input => input.binding === 2).kept);
		const code = withItem(isSingle ? single(source) : source);
		return difference(measured(await calculated(gpu, item, code, groups && groups(places)), item), item);
	};
	const apply = (base, gpu, without, isSingle) => {
		for (const [map, name] of taken(base, gpu).used) if (without.includes(map)) delete Module[map][name];
		if (!isSingle) return;
		const { name } = taken(base, gpu);
		for (const key of [name, name + "_p17"]) if (Module["strictShaders"][key]) Module["strictShaders"][key] = single(Module["strictShaders"][key]);
	};
	const about = gpu => {
		const info = gpu.adapter.info || {}, sizes = info.subgroupMinSize ? info.subgroupMinSize + "-" + info.subgroupMaxSize : "none";
		return [info.vendor, info.architecture, info.device, info.description].filter(Boolean).join(" ") + ", subgroups " + (gpu.device.features.has("subgroups") ? sizes : "none") +
			", f16 " + (gpu.device.features.has("shader-f16") ? "yes" : "no") + ", workgroup memory " + gpu.device.limits.maxComputeWorkgroupStorageSize / 1024 + " KB, buffer " +
			Math.round(gpu.device.limits.maxStorageBufferBindingSize / 1048576) + " MB";
	};
	const ways = [[], ["strictSubgroups"], ["strictHalf"], ["strictHalf", "strictSubgroups"], ["strictLarger", "strictHalf"], maps].flatMap(without => [[without, false], [without, true]]).slice(1);
	const run = async (data, report, broken = {}) => {
		const gpu = await opened(), changes = [], failed = [], apart = {};
		let lost = "";
		gpu.device.lost.then(info => lost ||= info.message || info.reason);
		try {
			for (const item of data)
				compiled(gpu, item.code || withItem(Module["strictShaders"][taken(item.base, gpu).name + (item.isPacked ? "_p17" : "")]));
			for (const [at, item] of data.entries()) {
				report(at, data.length);
				const attempt = async (name, isSingle) => {
					try { return (broken[item.base + (name ? " " + name : "")] ? 9 : 0) + await (name ? tried(gpu, item, name, isSingle) : calculated(gpu, item, item.code).then(words => difference(measured(words, item), item))); }
					catch (error) { if (lost) throw error; apart[item.base + " error"] = String(error.message || error).slice(0, 200); return 9; }
				};
				const isOwn = !item.code, name = isOwn && taken(item.base, gpu).name;
				const first = await attempt(name, false);
				apart[name || item.base] = first;
				if (first < limit) continue;
				let isRight = false;
				if (isOwn)
					for (const [without, isSingle] of ways) {
						const other = taken(item.base, gpu, without).name;
						if (!isSingle && other === name || await attempt(other, isSingle) >= limit) continue;
						apply(item.base, gpu, without, isSingle);
						changes.push([item.base, without, isSingle]);
						isRight = true;
						break;
					}
				isRight || failed.push(item.base);
				isRight && changes.length && (apart[name + " replaced"] = first);
			}
		} catch (error) { failed.push("stopped: " + String(lost || error.message || error).slice(0, 200)); }
		const chip = about(gpu);
		lost ||= "done";
		gpu.device.destroy();
		return { chip, changes, failed, apart };
	};
	const again = async changes => {
		const gpu = await opened();
		for (const [base, without, isSingle] of changes) apply(base, gpu, without, isSingle);
		gpu.device.destroy();
	};
	const line = result => "Graphics check: " + result.chip + "; " + (result.failed.length ? "wrong: " + result.failed.join(", ") : "all shaders right") +
		(result.changes.length ? "; replaced: " + result.changes.map(([base, without, isSingle]) => base + (without.length ? " without " + without.map(map => map.slice(6).toLowerCase()).join("+") : "") + (isSingle ? " single" : "")).join(", ") : "");
	return { run, again, line, tried, ways: [[[], false]].concat(ways), calculated, measured, opened, single, withItem, taken };
})();
