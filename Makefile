# C2Si: the compiler binary, its tests and the C benchmarks. Plain make, system clang, no dependencies.
CC      := xcrun clang
MCPU    ?= native
CFLAGS  := -std=c17 -O3 -mcpu=$(MCPU) -g -Wall -Wextra -Werror -Wno-unused-function -arch arm64
# Accelerate's BLASSetThreading is macOS 15. On 14.x the compiler still builds (weak import) for `c2si tokenize`;
# quantizing a model there is not supported.
CFLAGS  += -Wno-error=unguarded-availability-new
LDLIBS  := -framework CoreFoundation -framework Accelerate -framework IOKit -lIOReport
RUNTIME := $(CURDIR)/runtime
MODEL   ?= data/models/qwen2.5-0.5b-instruct

SOURCES := $(wildcard src/*.c src/*/*.c)
LIBRARY := $(filter-out src/main.c,$(SOURCES))
HEADERS := $(wildcard src/*.h src/*/*.h)

.PHONY: all test features clean runtime-check metal-test
all: build/c2si

# The chat UI links only system ncurses. The session uses the existing chat interpreter.
PYTHON ?= python3
WORKSPACE ?= $(CURDIR)
BINDIR ?= $(HOME)/.local/bin
.PHONY: chat-ui chat test-chat install-cli
# The terminal interface is a self-contained C project with its own Makefile.
chat-ui: | build
	$(MAKE) -C frontend/chat/tui BUILD="$(CURDIR)/build"

# Debug interface with sanitizers and a mock model that needs no compiled checkpoint. install-cli-debug adds
# `c2si-debug` next to `c2si` in BINDIR.
.PHONY: chat-ui-debug chat-debug install-cli-debug
chat-ui-debug: | build
	$(MAKE) -C frontend/chat/tui BUILD="$(CURDIR)/build" debug

chat-debug: | build
	$(MAKE) -C frontend/chat/tui BUILD="$(CURDIR)/build" WORKSPACE="$(WORKSPACE)" run-debug

install-cli-debug: | build
	$(MAKE) -C frontend/chat/tui BUILD="$(CURDIR)/build" BINDIR="$(BINDIR)" install-debug

install-cli: build/c2si chat-ui
	"$(PYTHON)" frontend/install_command.py "$(BINDIR)"

test-chat: chat-ui
	$(MAKE) -C frontend/chat/tui BUILD="$(CURDIR)/build" mock
	"$(PYTHON)" -B tests/test_chat_mock.py
	"$(PYTHON)" -B tests/test_chat_command.py
	"$(PYTHON)" -B tests/test_chat_catalog.py
	"$(PYTHON)" -B tests/test_workspace_tools.py
	"$(PYTHON)" -B tests/test_chat_session.py
	"$(PYTHON)" -B tests/test_qwen4_tools.py
	"$(PYTHON)" -B tests/test_chat_terminal.py
	"$(PYTHON)" -B tests/test_chat_ui.py

.PHONY: test-mapped
test-mapped: build/c2si
	"$(PYTHON)" -B tests/check_mapped_text.py

# The shared FP32 reference on a params.json hybrid checkpoint against NumPy; needs a Python with NumPy, e.g.
# PYTHON=build/certify-venv/bin/python make test (system python3 has none).
.PHONY: test-hybrid-reference
test-hybrid-reference: build/c2si
	"$(PYTHON)" -B tests/check_hybrid_reference.py

# The same checkpoint quantized, lowered, linked and run natively against the packed C reference (NumPy as above).
.PHONY: test-hybrid-native
test-hybrid-native: build/c2si build/test_hybrid_native
	"$(PYTHON)" -B tests/check_hybrid_native.py

chat: chat-ui
	"$(PYTHON)" frontend/chat/app.py --workspace "$(WORKSPACE)"

OBJECTS := $(patsubst src/%.c,build/obj/%.o,$(LIBRARY))
REFERENCE_OBJECTS := $(filter-out build/obj/compile.o build/obj/lower/% build/obj/emit/% build/obj/target/%,$(OBJECTS))
OBJECTS += build/obj/reference_id.o
CPPFLAGS += -DRUNTIME_DIR='"$(RUNTIME)"'

# Native-only changes do not change the checkpoint reference used by the search and gate.
build/obj/reference_id.o: $(REFERENCE_OBJECTS)
	@set -e; trap 'rm -f $@.stripped $@.hashes' EXIT; \
	for obj in $^; do \
		xcrun strip -S -o $@.stripped "$$obj"; \
		/usr/bin/shasum -a 256 < $@.stripped; \
	done > $@.hashes; \
	/usr/bin/shasum -a 256 $@.hashes | awk '{ print "const char modelc_reference_id[65] = \"" $$1 "\";" }' | $(CC) $(CFLAGS) -x c -c - -o $@

build/obj/%.o: src/%.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CPPFLAGS) $(CFLAGS) -MMD -MP -c $< -o $@

build/obj/reference/ple_bundle.o: CFLAGS += -fblocks

-include $(OBJECTS:.o=.d)

build/modelc: src/main.c $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(OBJECTS) $(LDLIBS) -o $@

# Both command names use the same executable.
build/c2si: build/modelc
	ln -sfn modelc $@

build/test_group32: runtime/tech/group32.h runtime/tech/group32_kernel.h runtime/tech/mapped_matrix.h \
                    runtime/tech/affine_tile.h runtime/tech/hadamard.h runtime/tech/tile_format.h
build/test_dflash_cache: runtime/tech/dflash_cache.h
build/test_expert_widen: runtime/tech/e4m3_blocks.h
build/test_draft_policy: runtime/tech/draft_policy.h runtime/tech/draft_rank.h runtime/tech/verify_batch.h
build/test_draft_residency: runtime/tech/draft_residency.h
build/test_%: tests/test_%.c $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(OBJECTS) $(LDLIBS) -o $@

build/test_expert_schedule: tests/test_expert_schedule.c src/lower/expert_schedule.c src/common/util.c $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(filter %.c,$^) -o $@

build/fixtures/expert_schedule.h: build/test_expert_schedule Makefile
	@mkdir -p $(@D)
	$< --emit-runtime > $@.tmp
	mv $@.tmp $@

build/test_reference_parallel: tests/test_reference_parallel.c $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(OBJECTS) $(LDLIBS) -o $@

build/test_tech: tests/test_tech.c $(wildcard runtime/tech/*) $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -mcpu=native -fblocks -ffp-contract=off $< $(OBJECTS) $(LDLIBS) -o $@

build/test_ple_compact build/test_ple_mixed: CFLAGS += -fblocks
build/test_ple_compact build/test_ple_mixed: $(wildcard runtime/tech/ngram*)

.PHONY: test-ple-mixed
test-ple-mixed: build/test_ple_mixed
	$< build

.PHONY: test-ple-codec
build/test_ple_codec: tests/test_ple_codec.c build/obj/reference/ple_codec.o build/obj/common/util.o build/obj/common/json.o | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $^ $(LDLIBS) -o $@

test-ple-codec: build/test_ple_codec
	python3 -B tests/check_ple_codec.py $<

# PLE_TINY is the local vendor tiny checkpoint directory including oracle-carries.f32.
.PHONY: test-ple-native
build/make_ple_fixture: tests/make_ple_fixture.c $(OBJECTS) $(HEADERS) $(wildcard runtime/tech/ngram*) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter-out build/obj/lower/general.o build/obj/reference/bound_text.o build/obj/emit/link.o,$(OBJECTS)) $(LDLIBS) -o $@

test-ple-native: build/make_ple_fixture
	@test -n "$(PLE_TINY)" || { echo "set PLE_TINY to the local vendor tiny checkpoint" >&2; exit 1; }
	@set -e; dir=$$(mktemp -d "$(CURDIR)/build/ple-fixture.XXXXXX"); trap 'rm -rf "$$dir"' EXIT; \
	  mkdir "$$dir/deployed"; \
	  ln -s "$(CURDIR)/tests/fixtures/runtime/schedule.h" "$$dir/base_schedule.h"; \
	  ln -s "$(CURDIR)/tests/fixtures/runtime/forward.h" "$$dir/forward.h"; \
	  MODELC_THREADS=2 VECLIB_MAXIMUM_THREADS=1 build/make_ple_fixture "$(PLE_TINY)" "$$dir"; \
	  $(CC) $(CFLAGS) -std=gnu17 -fblocks -ffp-contract=off -I"$$dir" -Wl,-dead_strip -Wl,-segprot,__MODEL,r--,r-- \
	    -Xlinker -sectcreate -Xlinker __MODEL -Xlinker __weights -Xlinker "$$dir/weights.bin" \
	    tests/test_ple_native.c -o "$$dir/probe"; \
	  mv "$$dir/probe" "$$dir/probe.ple" "$$dir/deployed/"; \
	  "$$dir/deployed/probe" "$$dir/vector.bin"

runtime-check:
	$(CC) -mcpu=native -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime -fsyntax-only runtime/native.c
	$(CC) -mcpu=native -fblocks -fobjc-arc -Wall -Wextra -Werror -Wno-unused-function -fsyntax-only runtime/metal.m runtime/metal_loop.m

build/metal_ops.metallib: runtime/metal_ops.metal runtime/metal_ops.h runtime/metal_experts.metal runtime/metal_experts.h | build
	$(METAL_CC) -fmodules-cache-path="$(CURDIR)/build/modules" -O3 -std=metal3.1 -fno-fast-math -ffp-contract=off $< -o $@

build/test_metal_ops: tests/test_metal_ops.m runtime/expert_format.h runtime/metal_ops.h runtime/metal_experts.h runtime/metal_pipeline.h runtime/metal_loop.h runtime/metal_loop.m | build
	$(CC) -O2 -Wall -Wextra -Werror -fobjc-arc $< runtime/metal_loop.m -framework Metal -framework Foundation -o $@

build/metal_ops.%.metallib: build/metal_ops.metallib runtime/metal_archive.sh
	/bin/sh runtime/metal_archive.sh $< $@ $*

METAL_SUFFIX = $(if $(MODELC_METAL_ARCH),.$(MODELC_METAL_ARCH))
METAL_OPS_LIB = build/metal_ops$(METAL_SUFFIX).metallib
METAL_FIXTURE_FLAGS = -O2 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function \
    -Itests/fixtures/runtime -Ibuild/fixtures -DTEST_METAL_DEVICE -DGPU_HYBRID=1 -DMODEL_GPU_HYBRID=1 \
    -DMODEL_GPU_HYBRID_RESIDUAL=0 -DMODEL_GPU_HYBRID_MESSAGE=0 -DMODELC_METAL_ARCHIVE=$(if $(MODELC_METAL_ARCH),1,0) \
    -fobjc-arc -framework Metal -framework Foundation -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __metallib -Xlinker $(METAL_OPS_LIB)
METAL_FIXTURE_DEPS = runtime/native.c $(wildcard runtime/metal*.m runtime/*.h runtime/tech/* tests/fixtures/runtime/*) $(METAL_OPS_LIB)
build/test_hyper_device$(METAL_SUFFIX): tests/test_hyper_native.c src/reference/tech_hyper.c src/reference/tech_hyper.h $(METAL_FIXTURE_DEPS)
	$(CC) $(METAL_FIXTURE_FLAGS) $< runtime/metal.m src/reference/tech_hyper.c src/common/util.c -framework Accelerate -o $@
build/test_shared_device$(METAL_SUFFIX): tests/test_metal_groups.c tests/test_expert_io.c build/fixtures/expert_schedule.h build/fixtures/shared_driver.h $(METAL_FIXTURE_DEPS)
	$(CC) $(METAL_FIXTURE_FLAGS) $< runtime/metal.m -o $@

metal-test: build/test_metal_ops $(METAL_OPS_LIB) build/test_shared_device$(METAL_SUFFIX) build/test_hyper_device$(METAL_SUFFIX)
	build/test_metal_ops $(word 2,$^) $(if $(MODELC_METAL_ARCH),--archive)
	build/test_shared_device$(METAL_SUFFIX)
	build/test_hyper_device$(METAL_SUFFIX)

# Missing checkpoints fail by default. MODELC_ALLOW_SKIP=1 permits partial local runs.
MODEL_TESTS := test_model test_tokenizer test_reference
TINY        ?= data/models/tiny-qwen2
TINY_MOE    ?= data/models/tiny-qwen3moe
TINY_INKLING ?= data/models/tiny-inkling2
with_model = python3 tests/with_model.py

build/test_tune_cache: tests/test_tune_cache.c src/lower/tune.c $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter-out build/obj/lower/tune.o,$(OBJECTS)) $(LDLIBS) -o $@

build/test_score_rows: tests/test_score_rows.c src/reference/reference.c $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter-out build/obj/reference/reference.o,$(OBJECTS)) $(LDLIBS) -o $@

build/test_adaptive_prefill: tests/test_adaptive_prefill.c runtime/tech/adaptive_prefill.h runtime/metal.h
build/test_sme_ring build/test_bf16_sme build/test_sme_outliers build/test_sme_expert build/test_adaptive_prefill build/test_message_schedule build/test_expert_io build/test_expert_unpack build/test_metal_groups build/test_ple_prefetch: build/test_%: tests/test_%.c runtime/native.c runtime/expert_format.h runtime/expert_layout.h $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O2 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $(TEST_CPPFLAGS) $< -o $@

build/test_ple_prefetch_mixed: tests/test_ple_prefetch.c runtime/native.c $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O2 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -DTEST_PLE_MIXED -Itests/fixtures/runtime $< -o $@

build/test_metal_groups build/test_expert_io: TEST_CPPFLAGS += -Ibuild/fixtures
build/test_metal_groups build/test_expert_io: build/fixtures/expert_schedule.h

build/test_deltanet_native: tests/test_deltanet_native.c src/reference/tech_deltanet.c src/reference/tech_deltanet.h runtime/native.c $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< src/reference/tech_deltanet.c src/common/util.c -framework Accelerate -o $@

build/test_hyper_native: tests/test_hyper_native.c src/reference/tech_hyper.c src/reference/tech_hyper.h runtime/native.c $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< src/reference/tech_hyper.c src/common/util.c -framework Accelerate -o $@

build/test_pool_wait: tests/test_pool_wait.c runtime/native.c runtime/expert_format.h runtime/expert_layout.h $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O2 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< -o $@

build/test_attention_bf16: tests/test_attention_bf16.c runtime/native.c runtime/expert_format.h runtime/expert_layout.h $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< -o $@

build/test_attention_scan: tests/test_attention_scan.c runtime/native.c runtime/expert_format.h runtime/expert_layout.h $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< -o $@

build/test_kv_spill: tests/test_kv_spill.c runtime/tech/kv_spill.h | build
	$(CC) -std=c17 -O2 -Wall -Wextra -Werror -Wno-unused-function $< -o $@

build/test_qsa_native: tests/test_qsa_native.c runtime/native.c runtime/expert_format.h runtime/expert_layout.h $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< -o $@

build/test_attention_pages: tests/test_attention_pages.c runtime/native.c runtime/expert_format.h runtime/expert_layout.h $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< -o $@

build/test_expert_order: runtime/expert_layout.h

build/test_moe_cache: tests/test_moe_cache.c src/analysis/moe.c src/common/json.c src/common/util.c $(HEADERS) | build
	$(CC) $(CFLAGS) -Wl,-dead_strip $< src/common/json.c src/common/util.c -o $@

# Numerical, scheduling and measurement regressions that need no checkpoint.
.PHONY: test-planning
test-planning: build/test_moe_cache build/test_expert_order build/test_expert_schedule build/test_row_plan build/test_domain_alloc build/test_lower_plan build/test_expert_widen build/test_text_config build/test_sme_outliers build/test_sme_expert build/test_bf16_sme build/test_reference_parallel
	build/test_moe_cache build
	build/test_expert_order build
	build/test_expert_schedule
	build/test_row_plan
	build/test_domain_alloc
	build/test_lower_plan
	build/test_expert_widen
	build/test_text_config
	MODEL_THREADS=1 build/test_sme_outliers
	build/test_sme_expert
	build/test_bf16_sme
	build/test_reference_parallel
	python3 -B tests/test_pareto.py
	python3 -B tests/test_routing_locality.py
	python3 -B tests/test_expert_cost.py
	python3 -B tests/test_expert_trace.py
	python3 -B tests/test_context_select.py
	python3 -B tests/test_demand_trace.py
	python3 -B tests/test_draft_routes.py
	python3 -B tests/test_chat_run.py
	$(MAKE) test-chat
	python3 -B tests/test_moe_matrix.py
	python3 -B tests/test_bench_compare.py
	python3 -B tests/test_qualify_draft.py
	python3 -B tests/test_bench_ablation.py
	python3 -B tests/test_replay.py
	python3 -B tests/test_long_gate.py
	sh tests/check_emitted_kernels.sh
	python3 -B tools/roadmap.py --check

build/test_text_config: tests/test_text_config.c src/frontend/model.c src/common/json.c src/common/util.c $(HEADERS) | build
	$(CC) $(CFLAGS) -Wl,-dead_strip $< src/common/json.c src/common/util.c -o $@

# These include the source they check: the runtime, lower.c, metal.m (with the tiny archive).
build/test_tech_parity build/test_runtime_audit: build/test_%: tests/test_%.c runtime/native.c $(wildcard runtime/tech/* tests/fixtures/runtime/*) | build
	$(CC) -O3 -mcpu=native -Wl,-dead_strip -fblocks -ffp-contract=off -Wall -Wextra -Werror -Wno-unused-function -Itests/fixtures/runtime $< -o $@
build/test_gpu_rule: tests/test_gpu_rule.c src/lower/lower.c $(OBJECTS) $(HEADERS) | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $< $(filter-out build/obj/lower/lower.o,$(OBJECTS)) $(LDLIBS) -o $@
build/test_metal_runtime: tests/test_metal_runtime.m runtime/metal.m build/dense.metallib
	$(CC) -O2 -Wall -Wextra -Werror -Wno-unused-function -fobjc-arc $< -framework Metal -framework Foundation -Wl,-sectcreate,__TEXT,__metallib,build/dense.metallib -o $@

test-audit: build/modelc build/test_eval_tune build/test_moe_rows build/test_score_from build/test_gpu_rule build/test_tech_parity build/test_runtime_audit build/test_metal_runtime build/test_attention_scratch
	build/test_eval_tune
	build/test_moe_rows
	build/test_gpu_rule
	build/test_tech_parity
	build/test_runtime_audit build
	build/test_metal_runtime
	build/test_attention_scratch
	$(with_model) build/test_score_from "$(TINY_MOE)"
	$(with_model) --check "$(TINY)"; s=$$?; if [ $$s -eq 0 ]; then python3 -B tests/check_cache_carry.py build/modelc "$(TINY)" tests/fixtures/tiny-qwen2-bits.json; elif [ $$s -ne 77 ]; then exit $$s; fi

test: test-planning test-audit runtime-check test-hybrid-reference test-hybrid-native build/test_deltanet_native build/test_hyper_native build/test_message_schedule build/test_expert_io build/test_expert_unpack build/test_ple_prefetch build/test_ple_prefetch_mixed build/test_ple_mixed build/test_adaptive_prefill build/test_tune_cache build/test_score_rows build/test_gate build/test_sme_ring build/test_attention_bf16 build/test_attention_pages build/test_attention_scan build/test_qsa_native build/test_kv_spill build/test_dspark_block build/test_widths_report build/test_json build/test_quant build/test_joint_refine build/test_compensate build/test_group32 build/test_dflash_cache build/test_draft_residency build/test_draft_policy $(addprefix build/,$(MODEL_TESTS)) build/test_moe build/test_moe_native build/test_moe_small build/test_inkling build/test_inkling_native build/test_tech build/modelc build/test_table_native
	MODEL_THREADS=1 build/test_sme_ring
	build/test_sme_ring
	build/test_attention_bf16
	build/test_attention_bf16 build
	build/test_deltanet_native
	build/test_hyper_native
	build/test_attention_pages
	build/test_qsa_native build
	build/test_attention_scan build
	build/test_kv_spill build
	build/test_tune_cache
	build/test_score_rows
	build/test_adaptive_prefill
	MODEL_THREADS=2 build/test_message_schedule
	build/test_expert_io build
	build/test_expert_unpack build
	build/test_ple_prefetch build
	build/test_ple_prefetch_mixed build
	build/test_ple_mixed build
	MODEL_THREADS=5 build/test_message_schedule
	build/test_gate
	build/test_dspark_block
	python3 -I tests/test_dspark_schema.py build/test_inkling
	python3 -I tests/check_checkpoint_metadata.py build/modelc build/test_tech
	python3 -I tests/check_gate_detached.py --c2si build/modelc --work build --cache build/cache
	python3 -I tests/check_link_target.py build/modelc
	build/test_widths_report
	build/test_json
	build/test_tokenizer --synthetic build build/modelc
	build/test_quant
	build/test_group32
	build/test_dflash_cache
	build/test_draft_residency
	build/test_draft_policy
	python3 -I tools/check_tech.py build/tech.bin && build/test_tech build/tech.bin
	@for t in $(MODEL_TESTS); do $(with_model) build/$$t "$(MODEL)" || exit 1; done
	$(with_model) build/test_compensate data/models/tiny-qwen3
	$(with_model) build/test_score_rows "$(TINY_MOE)" packed-score
	$(with_model) build/test_moe "$(TINY_MOE)"
	$(with_model) build/test_moe_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-bits.json
	$(with_model) build/test_moe_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-low-bits.json
	$(with_model) build/test_moe_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-projection-bits.json
	$(with_model) build/test_moe_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-ternary-projection-bits.json
	$(with_model) build/test_moe_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-sme-projection-bits.json
	$(with_model) build/test_moe_small "$(TINY_MOE)"
	$(with_model) build/test_compensate "$(TINY_MOE)"
	$(with_model) --check "$(TINY_MOE)"; s=$$?; if [ $$s -eq 0 ]; then python3 -B tests/check_bits_resume.py build/modelc "$(TINY_MOE)" data/corpora; elif [ $$s -ne 77 ]; then exit $$s; fi
	$(with_model) --check "$(TINY_INKLING)"; s=$$?; if [ $$s -eq 0 ]; then build/test_moe_small measurement-storage "$(TINY_INKLING)"; elif [ $$s -ne 77 ]; then exit $$s; fi
	$(with_model) build/test_inkling "$(TINY_INKLING)"
	$(with_model) build/test_inkling_native "$(TINY_INKLING)"
	$(with_model) tests/link.sh "$(TINY)"
	$(with_model) build/test_table_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-table.json
	$(with_model) build/test_table_native "$(TINY_INKLING)" tests/fixtures/tiny-inkling2-table.json 8 48 --synthetic

features: build/modelc build/test_inkling_native build/test_table_native
	tests/features.sh data/models/tiny-qwen3 "$(TINY_MOE)" "$(TINY_INKLING)"
	$(with_model) build/test_table_native "$(TINY_INKLING)" tests/fixtures/tiny-inkling2-projection.json 8 48 --synthetic
	$(with_model) build/test_table_native "$(TINY)" tests/fixtures/tiny-qwen2-table.json
	$(with_model) build/test_table_native "$(TINY_MOE)" tests/fixtures/tiny-qwen3moe-table.json
	$(with_model) build/test_table_native "$(TINY_INKLING)" tests/fixtures/tiny-inkling2-table.json 8 48 --synthetic

build:
	mkdir -p build

clean:
	@test ! -d build || find build -mindepth 1 -maxdepth 1 ! -name cache ! -name 'certif*' ! -name final-test -exec rm -rf {} +

# Tiny dense archive. DENSE_BASE may point at a pre-refactor archive for byte comparisons.
METAL_CC = $(if $(MODELC_METAL),$(MODELC_METAL),xcrun metal)
DENSE_DIMS = -DMODEL_WIDTH=128 -DMODEL_HIDDEN=256 -DMODEL_HEAD_WIDTH=64 -DMODEL_HEADS=2 -DMODEL_KV_HEADS=1 -DMODEL_KV=64 -DMODEL_ATTENTION_SCALE=0.125f -DMODEL_NORM_EPS=1e-6f
build/dense.metallib: runtime/prefill.metal runtime/metal_matrix.h | build
	$(METAL_CC) -fmodules-cache-path="$(CURDIR)/build/modules" -O3 -std=metal3.1 $(DENSE_DIMS) $< -o $@
build/dense.%.metallib: build/dense.metallib runtime/metal_archive.sh
	/bin/sh runtime/metal_archive.sh $< $@ $* "$(MODELC_METAL)" fast
build/test_metal_dense: tests/test_metal_dense.m runtime/metal_pipeline.h | build
	$(CC) -O2 -Wall -Wextra -Werror -fobjc-arc $< -framework Metal -framework Foundation -o $@
.PHONY: metal-dense-test
metal-dense-test: build/test_metal_dense $(if $(MODELC_METAL_ARCH),build/dense.$(MODELC_METAL_ARCH).metallib)
	@test -n "$(MODELC_METAL_ARCH)" || { echo "set MODELC_METAL_ARCH for the dense archive"; exit 1; }
	$^ $(DENSE_BASE)

build/test_shared_driver: tests/test_shared_driver.c src/emit/shared_driver.h src/lower/moe_visit.h | build
	$(CC) -std=c17 -Wall -Wextra -Werror $< -o $@
build/fixtures/shared_driver.h: build/test_shared_driver
	@mkdir -p $(@D)
	$< > $@.tmp
	mv $@.tmp $@
build/test_metal_groups build/test_expert_io: build/fixtures/shared_driver.h
build/test_metal_groups: tests/test_expert_io.c

.PHONY: metal-foundations-check
build/test_metal_metrics: tests/test_metal_metrics.c runtime/metal_metrics.h | build
	$(CC) -std=c17 -Wall -Wextra -Werror $< -o $@
build/test_metal_plan: runtime/metal_plan.h
build/test_adaptive_prefill build/test_metal_groups: runtime/metal_workspace.h runtime/metal_metrics.h
metal-foundations-check: runtime-check build/test_metal_metrics build/test_metal_plan build/test_metal_groups build/test_adaptive_prefill build/test_expert_io build/test_qsa_native build/test_metal_ops
	build/test_metal_metrics
	build/test_metal_plan
	build/test_metal_groups
	build/test_adaptive_prefill
	build/test_expert_io build
	build/test_qsa_native build
	build/test_metal_ops --missing-archive
