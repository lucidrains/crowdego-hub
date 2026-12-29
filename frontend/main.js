import "htmx.org";
import { computed, createApp, h, reactive, ref, Teleport } from "vue";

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

function formatBytes(bytes) {
	if (!bytes || bytes < 1024) {
		return `${bytes || 0} B`;
	}
	if (bytes < 1024 * 1024) {
		return `${(bytes / 1024).toFixed(1)} KB`;
	}
	return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function initDropzone() {
	const dropzone = document.getElementById("upload-dropzone");
	const input = document.getElementById("id_file");
	const titleEl = document.getElementById("dropzone-title");
	const subEl = document.getElementById("dropzone-sub");
	if (!dropzone || !input || !titleEl || !subEl) {
		return;
	}

	function syncFileState() {
		const file = input.files?.[0];
		if (file) {
			dropzone.classList.add("has-file");
			titleEl.textContent = file.name;
			subEl.textContent = `${formatBytes(file.size)} · ready to upload`;
		} else {
			dropzone.classList.remove("has-file");
			titleEl.textContent = "Drop an egocentric clip or browse";
			subEl.textContent =
				"Auto-screens hands & POV, reconstructs 3D MANO, and queues RL → VLA";
		}
	}

	input.addEventListener("change", syncFileState);
	for (const evt of ["dragenter", "dragover"]) {
		dropzone.addEventListener(evt, (event) => {
			event.preventDefault();
			dropzone.classList.add("is-dragover");
		});
	}
	for (const evt of ["dragleave", "drop"]) {
		dropzone.addEventListener(evt, () => {
			dropzone.classList.remove("is-dragover");
		});
	}
}

function initStudioTabs() {
	const tabBar = document.querySelector("[data-studio-tabs]");
	if (!tabBar) {
		return;
	}

	function applyTab(tab) {
		const buttons = tabBar.querySelectorAll("[data-tab]");
		for (const btn of buttons) {
			btn.classList.toggle("active", btn.getAttribute("data-tab") === tab);
		}
		const panels = document.querySelectorAll("[data-studio-panel]");
		for (const panel of panels) {
			const kind = panel.getAttribute("data-studio-panel");
			const visible = tab === "all" || kind === tab;
			panel.classList.toggle("studio-hidden", !visible);
		}
		tabBar.setAttribute("data-active-tab", tab);
	}

	tabBar.addEventListener("click", (event) => {
		const btn = event.target.closest("[data-tab]");
		if (!btn) {
			return;
		}
		applyTab(btn.getAttribute("data-tab") || "all");
	});

	document.body.addEventListener("htmx:afterSettle", () => {
		const current = tabBar.getAttribute("data-active-tab") || "all";
		if (current !== "all") {
			applyTab(current);
		}
	});
}

function mountUploadConfigurator() {
	const mountTarget = document.getElementById("vue-app");
	if (!mountTarget) {
		return;
	}

	const catalog = readCatalog();

	createApp({
		setup() {
			const bySlug = new Map(catalog.map((proc) => [proc.slug, proc]));
			const showAdvanced = ref(false);
			const selected = reactive(
				Object.fromEntries(catalog.map((proc) => [proc.slug, false])),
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
				if (!bySlug.has(slug)) {
					return;
				}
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

			function applyPreset(mode) {
				for (const proc of catalog) {
					selected[proc.slug] = false;
				}
				if (mode === "full" && bySlug.has("vla_policy")) {
					enableWithDeps("video_metadata");
					enableWithDeps("hand_kinematics");
					enableWithDeps("vla_policy");
				} else {
					for (const proc of catalog) {
						if (proc.default_enabled) {
							enableWithDeps(proc.slug);
						}
					}
				}
			}

			// Default to full one-tap pipeline (Screen -> WiLoR -> RL -> PiZero VLA)
			applyPreset("full");

			const neuralProcessors = computed(() =>
				catalog.filter((proc) => proc.kind === "neural"),
			);
			const symbolicProcessors = computed(() =>
				catalog.filter((proc) => proc.kind === "symbolic"),
			);
			const activeSlugs = computed(() =>
				catalog.filter((proc) => selected[proc.slug]).map((proc) => proc.slug),
			);
			const handAssetChoices = computed(() => {
				const sm = bySlug.get("supermimic_policy");
				const spec = (sm?.params || []).find((p) => p.name === "hand_asset");
				return spec?.choices || [];
			});
			const isFullPipeline = computed(
				() =>
					Boolean(selected.vla_policy) && Boolean(selected.supermimic_policy),
			);
			const serializedParams = computed(() => {
				const out = {};
				for (const slug of activeSlugs.value) {
					out[slug] = params[slug] || {};
				}
				return JSON.stringify(out);
			});

			const stageNodes = computed(() => [
				{
					num: "01",
					label: "Screen",
					sub: "Hands + POV",
					active: Boolean(selected.hand_detect || selected.egocentric_classify),
					neural: false,
				},
				{
					num: "02",
					label: "WiLoR 3D",
					sub: "21-kp MANO",
					active: Boolean(selected.wilor_hands),
					neural: true,
				},
				{
					num: "03",
					label: "RL Sim",
					sub: params.supermimic_policy?.hand_asset || "MuJoCo",
					active: Boolean(selected.supermimic_policy),
					neural: true,
				},
				{
					num: "04",
					label: "PiZero VLA",
					sub: "SigLIP + π₀",
					active: Boolean(selected.vla_policy),
					neural: true,
				},
			]);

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
						h("p", { class: "subtle", style: "margin: 0;" }, proc.description),
						deps.length > 0
							? h(
									"div",
									{ class: "subtle mono" },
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
						h("h3", title),
						h("span", { class: `badge badge-${kindBadge}` }, kindBadge),
					]),
					h("div", { class: "proc-list" }, list.map(renderCard)),
				]);
			}

			const hasAdvancedSlot = Boolean(
				document.getElementById("vue-advanced-slot"),
			);

			return () => {
				const advancedDrawer = showAdvanced.value
					? h(
							"div",
							{
								class: "subcard stack-sm",
								style: "margin-top: 0.25rem;",
							},
							[
								h("div", { class: "row-between" }, [
									h("strong", "Pipeline DAG & Hyperparameters"),
									h(
										"span",
										{ class: "subtle mono" },
										`${activeSlugs.value.length}/${catalog.length} processors enabled`,
									),
								]),
								renderGroup(
									"Neural Processors",
									"neural",
									neuralProcessors.value,
								),
								renderGroup(
									"Symbolic Processors",
									"symbolic",
									symbolicProcessors.value,
								),
								h("div", { class: "dag-bar mono" }, [
									"Execution order: ",
									activeSlugs.value.length > 0
										? activeSlugs.value.join(" → ")
										: "(defaults)",
								]),
							],
						)
					: null;

				return h("div", { class: "subcard stack", style: "height: 100%;" }, [
					// Always emit active processors + params into the parent <form>
					...activeSlugs.value.map((slug) =>
						h("input", {
							key: `hidden-${slug}`,
							type: "hidden",
							name: "processors",
							value: slug,
						}),
					),
					h("input", {
						type: "hidden",
						name: "params_json",
						value: serializedParams.value,
					}),

					// Mode selector
					h("div", { class: "field" }, [
						h("label", "Pipeline mode"),
						h("div", { class: "segmented", style: "width: 100%;" }, [
							h(
								"button",
								{
									type: "button",
									style: "flex: 1;",
									class: [
										"seg-btn",
										isFullPipeline.value ? "active-brand" : "",
									],
									onClick: () => applyPreset("full"),
								},
								"Full Pipeline (RL → VLA)",
							),
							h(
								"button",
								{
									type: "button",
									style: "flex: 1;",
									class: ["seg-btn", !isFullPipeline.value ? "active" : ""],
									onClick: () => applyPreset("capture"),
								},
								"Extract 3D Hands",
							),
						]),
					]),

					// Visual 4-stage pipeline preview
					h(
						"div",
						{ class: "flow-preview" },
						stageNodes.value.map((node) =>
							h(
								"div",
								{
									key: node.num,
									class: [
										"flow-node",
										node.active
											? node.neural
												? "active-neural"
												: "active"
											: "",
									],
								},
								[
									h("span", { class: "flow-node-num" }, node.num),
									h("span", { class: "flow-node-label" }, node.label),
									h("span", { class: "flow-node-sub" }, node.sub),
								],
							),
						),
					),

					// Target robot hand pills (when RL/VLA enabled)
					handAssetChoices.value.length > 0 && params.supermimic_policy
						? h("div", { class: "field" }, [
								h("label", "Target robot hand"),
								handAssetChoices.value.length <= 4
									? h(
											"div",
											{ class: "pill-group" },
											handAssetChoices.value.map((choice) =>
												h(
													"button",
													{
														key: choice,
														type: "button",
														class: [
															"choice-pill",
															params.supermimic_policy.hand_asset === choice
																? "active"
																: "",
														],
														onClick: () => {
															params.supermimic_policy.hand_asset = choice;
														},
													},
													choice,
												),
											),
										)
									: h(
											"select",
											{
												value: params.supermimic_policy.hand_asset,
												onChange: (event) => {
													params.supermimic_policy.hand_asset =
														event.target.value;
												},
											},
											handAssetChoices.value.map((choice) =>
												h("option", { value: choice, key: choice }, choice),
											),
										),
							])
						: null,

					// Primary CTA + progressive disclosure toggle
					h(
						"div",
						{
							class: "stack-sm",
							style: "margin-top: auto; padding-top: 0.25rem;",
						},
						[
							h(
								"button",
								{ type: "submit", class: "btn-lg", style: "width: 100%;" },
								isFullPipeline.value
									? "Upload & Run RL → PiZero VLA"
									: "Upload & Extract 3D Hands",
							),
							h(
								"button",
								{
									type: "button",
									class: "adv-toggle",
									onClick: () => {
										showAdvanced.value = !showAdvanced.value;
									},
								},
								[
									h(
										"span",
										`Customize stages & hyperparameters (${activeSlugs.value.length} active)`,
									),
									h("span", showAdvanced.value ? "▴" : "▾"),
								],
							),
						],
					),

					hasAdvancedSlot
						? h(Teleport, { to: "#vue-advanced-slot" }, advancedDrawer)
						: advancedDrawer,
				]);
			};
		},
	}).mount(mountTarget);
}

initDropzone();
initStudioTabs();
mountUploadConfigurator();
