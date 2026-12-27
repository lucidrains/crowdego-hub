import "htmx.org";
import { computed, createApp, h, reactive } from "vue";

function readCatalog() {
	const el = document.getElementById("processor-catalog");
	if (!el?.textContent) {
		return [];
	}
	try {
		const parsed = JSON.parse(el.textContent);
		return Array.isArray(parsed) ? parsed : [];
	} catch {
		return [];
	}
}

const mountTarget = document.getElementById("vue-app");

if (mountTarget) {
	const catalog = readCatalog();

	createApp({
		setup() {
			const bySlug = new Map(catalog.map((proc) => [proc.slug, proc]));
			const selected = reactive(
				Object.fromEntries(
					catalog.map((proc) => [proc.slug, Boolean(proc.default_enabled)]),
				),
			);
			const params = reactive(
				Object.fromEntries(
					catalog.map((proc) => [
						proc.slug,
						Object.fromEntries(
							(proc.params || []).map((spec) => [spec.name, spec.default]),
						),
					]),
				),
			);

			function enableWithDeps(slug) {
				selected[slug] = true;
				const proc = bySlug.get(slug);
				for (const dep of proc?.requires || []) {
					if (!selected[dep]) {
						enableWithDeps(dep);
					}
				}
			}

			function disableWithDependents(slug) {
				selected[slug] = false;
				for (const proc of catalog) {
					if ((proc.requires || []).includes(slug) && selected[proc.slug]) {
						disableWithDependents(proc.slug);
					}
				}
			}

			function toggleProcessor(slug, checked) {
				if (checked) {
					enableWithDeps(slug);
				} else {
					disableWithDependents(slug);
				}
			}

			const neuralProcessors = computed(() =>
				catalog.filter((proc) => proc.kind === "neural"),
			);
			const symbolicProcessors = computed(() =>
				catalog.filter((proc) => proc.kind === "symbolic"),
			);
			const activeSlugs = computed(() =>
				catalog.filter((proc) => selected[proc.slug]).map((proc) => proc.slug),
			);
			const serializedParams = computed(() => {
				const out = {};
				for (const slug of activeSlugs.value) {
					out[slug] = params[slug] || {};
				}
				return JSON.stringify(out);
			});

			function renderParamControl(slug, spec) {
				const value = params[slug][spec.name];
				if (spec.type === "select") {
					return h(
						"select",
						{
							value,
							onChange: (event) => {
								params[slug][spec.name] = event.target.value;
							},
						},
						(spec.choices || []).map((choice) =>
							h("option", { value: choice, key: choice }, choice),
						),
					);
				}
				if (spec.type === "bool") {
					return h("input", {
						type: "checkbox",
						checked: Boolean(value),
						onChange: (event) => {
							params[slug][spec.name] = event.target.checked;
						},
					});
				}
				return h("input", {
					type:
						spec.type === "int" || spec.type === "float" ? "number" : "text",
					step: spec.type === "float" ? "any" : "1",
					min: spec.min ?? undefined,
					max: spec.max ?? undefined,
					value,
					onInput: (event) => {
						params[slug][spec.name] = event.target.value;
					},
				});
			}

			function renderCard(proc) {
				const isSelected = Boolean(selected[proc.slug]);
				const deps = proc.requires || [];
				return h(
					"div",
					{
						key: proc.slug,
						class: ["proc-card", isSelected ? "selected" : ""],
					},
					[
						h("div", { class: "proc-header" }, [
							h("label", { class: "proc-toggle" }, [
								h("input", {
									type: "checkbox",
									name: "processors",
									value: proc.slug,
									checked: isSelected,
									onChange: (event) =>
										toggleProcessor(proc.slug, event.target.checked),
								}),
								h("span", proc.display_name),
							]),
							h(
								"span",
								{ class: `badge badge-${proc.kind}` },
								proc.queue === proc.kind
									? proc.kind
									: `${proc.kind} · ${proc.queue}`,
							),
						]),
						h(
							"p",
							{ class: "muted", style: "margin: 0; font-size: 0.82rem;" },
							proc.description,
						),
						deps.length > 0
							? h(
									"div",
									{ class: "muted mono" },
									`requires: ${deps.join(", ")}`,
								)
							: null,
						isSelected && (proc.params || []).length > 0
							? h(
									"div",
									{ class: "proc-params" },
									proc.params.map((spec) =>
										h("div", { key: spec.name, class: "proc-param-field" }, [
											h("label", { title: spec.help_text }, spec.label),
											renderParamControl(proc.slug, spec),
										]),
									),
								)
							: null,
					],
				);
			}

			function renderGroup(title, kindBadge, list) {
				if (list.length === 0) {
					return null;
				}
				return h("div", { class: "proc-group" }, [
					h("div", { class: "row-gap" }, [
						h("h3", { style: "margin: 0;" }, title),
						h("span", { class: `badge badge-${kindBadge}` }, kindBadge),
					]),
					h("div", { class: "proc-list" }, list.map(renderCard)),
				]);
			}

			return () =>
				h("div", [
					h("input", {
						type: "hidden",
						name: "params_json",
						value: serializedParams.value,
					}),
					renderGroup("Neural Processors", "neural", neuralProcessors.value),
					renderGroup(
						"Symbolic Processors",
						"symbolic",
						symbolicProcessors.value,
					),
					h("div", { class: "dag-bar mono" }, [
						"Selected pipeline: ",
						activeSlugs.value.length > 0
							? activeSlugs.value.join(" -> ")
							: "(none selected — defaults will run)",
					]),
				]);
		},
	}).mount(mountTarget);
}
