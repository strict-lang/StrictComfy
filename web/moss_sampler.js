const { app } = window.comfyAPI.app

const PRESETS = {
	best: { steps: 8, cfg: 1.0, spectrum: 'off', skip: 'off', scheduler: 'simple' },
	fast: { steps: 8, cfg: 1.0, spectrum: 'spectrum8_w3p3', skip: '6:36', scheduler: 'simple' },
	faster: { steps: 8, cfg: 1.0, spectrum: 'spectrum8_w2p3', skip: '6:36', scheduler: 'simple' },
	fastest: { steps: 4, cfg: 1.0, spectrum: 'spectrum4_w2p2', skip: '6:36', scheduler: 'simple' },
	fastest2steps: { steps: 2, cfg: 1.0, spectrum: 'off', skip: '6:36', scheduler: 'simple' },
	best25steps: { steps: 25, cfg: 3.0, spectrum: 'off', skip: 'off', scheduler: 'normal' },
	best50steps: { steps: 50, cfg: 3.0, spectrum: 'off', skip: 'off', scheduler: 'normal' }
}

const SPECTRUM_PAIRS = [[3, 3], [2, 3], [2, 2], [3, 2], [3, 4], [4, 3], [5, 3]]

function spectrumValues(steps) {
	const count = Math.max(1, Math.round(Number(steps) || 8))
	return ['off', ...SPECTRUM_PAIRS.filter(([warmup]) => count > warmup).map(([w, p]) => `spectrum${count}_w${w}p${p}`)]
}

function updateSpectrum(node, steps) {
	const spectrum = node.widgets?.find(w => w.name === 'spectrum')
	if (!spectrum)
		return
	const values = spectrumValues(steps)
	spectrum.options.values = values
	const match = /^spectrum\d+(_w\d+p\d+)$/.exec(String(spectrum.value || ''))
	if (match) {
		const next = `spectrum${Math.round(Number(steps) || 8)}${match[1]}`
		spectrum.value = values.includes(next) ? next : 'off'
	} else if (!values.includes(spectrum.value)) {
		spectrum.value = 'off'
	}
}

function renameControlWidget(node) {
	const control = node.widgets?.find(w => w.name === 'control_after_generate')
	if (control)
		control.label = 'randomize seed after generate'
}

app.registerExtension({
	name: 'StrictComfy.MossSampler',
	nodeCreated(node) {
		if (node.comfyClass !== 'StrictMossSampler')
			return
		renameControlWidget(node)
		const widget = name => node.widgets?.find(w => w.name === name)
		const quality = widget('quality')
		const steps = widget('steps')
		const cfg = widget('cfg')
		const spectrum = widget('spectrum')
		const skip = widget('skip')
		const scheduler = widget('scheduler')
		let syncing = false
		const applyPreset = name => {
			const preset = PRESETS[name]
			if (!preset)
				return
			syncing = true
			if (steps)
				steps.value = preset.steps
			if (cfg)
				cfg.value = preset.cfg
			updateSpectrum(node, preset.steps)
			if (spectrum)
				spectrum.value = preset.spectrum
			if (skip)
				skip.value = preset.skip
			if (scheduler)
				scheduler.value = preset.scheduler
			syncing = false
			app.graph?.setDirtyCanvas(true, true)
		}
		const wrap = (w, handler) => {
			if (!w)
				return
			const previous = w.callback
			w.callback = function (...args) {
				const result = previous?.apply(this, args)
				handler(w.value)
				return result
			}
		}
		wrap(quality, applyPreset)
		wrap(steps, value => {
			if (syncing)
				return
			updateSpectrum(node, value)
			if (quality && quality.value !== 'custom')
				quality.value = 'custom'
		})
		wrap(cfg, () => {
			if (!syncing && quality && quality.value !== 'custom')
				quality.value = 'custom'
		})
		wrap(spectrum, () => {
			if (!syncing && quality && quality.value !== 'custom')
				quality.value = 'custom'
		})
		const prevConfigure = node.onConfigure
		node.onConfigure = function (...args) {
			const result = prevConfigure?.apply(this, args)
			renameControlWidget(node)
			updateSpectrum(node, steps?.value)
			return result
		}
		updateSpectrum(node, steps?.value)
	}
})
