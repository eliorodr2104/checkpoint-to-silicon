# C2Si terminal chat: C17, the system ncurses, and IOKit for the GPU load. Nothing else.
#
#   make release          build/chat-ui, the interface that `c2si` opens (default)
#   make debug            build/debug/chat-ui with sanitizers, and build/debug/mock-session
#   make run-debug        rebuild, then open the debug interface on the mock model
#   make install-debug    install the `c2si-debug` command into BINDIR
#   make uninstall-debug  remove it
#   make clean
#
# Override on the command line: BUILD (default <repository>/build), BINDIR (~/.local/bin), WORKSPACE (run-debug),
# SANITIZE (default address,undefined; empty turns it off. Run `make clean` after changing it).
CC        := xcrun clang
CFLAGS    := -std=c17 -Wall -Wextra -Werror
BUILD     ?= $(abspath $(CURDIR)/../../../build)
BINDIR    ?= $(HOME)/.local/bin
WORKSPACE ?= $(CURDIR)
SANITIZE  ?= address,undefined
LIBS      := -lncurses -framework IOKit -framework CoreFoundation

SOURCES := $(filter-out debug/%,$(wildcard *.c */*.c */*/*.c))

RELEASE        := $(BUILD)/chat-ui
RELEASE_OBJDIR := $(BUILD)/chat-ui.obj
DEBUG_DIR      := $(BUILD)/debug
DEBUG          := $(DEBUG_DIR)/chat-ui
MOCK           := $(DEBUG_DIR)/mock-session
DEBUG_OBJDIR   := $(DEBUG_DIR)/obj
DEBUG_FLAGS    := -O0 -g3 -fno-omit-frame-pointer $(if $(SANITIZE),-fsanitize=$(SANITIZE))

RELEASE_OBJECTS := $(SOURCES:%.c=$(RELEASE_OBJDIR)/%.o)
DEBUG_OBJECTS   := $(SOURCES:%.c=$(DEBUG_OBJDIR)/%.o)
# The mock reuses the wire decoder, so it speaks exactly what the interface expects.
MOCK_OBJECTS    := $(addprefix $(DEBUG_OBJDIR)/,debug/mock_session.o backend/wire.o core/text.o)

LAUNCHER := $(BINDIR)/c2si-debug
MARKER   := \# Installed by C2Si frontend/chat/tui/Makefile

.PHONY: all release debug mock run-debug install-debug uninstall-debug clean
all: release
release: $(RELEASE)
debug: $(DEBUG) mock
mock: $(MOCK)

$(RELEASE): $(RELEASE_OBJECTS)
	@mkdir -p $(@D)
	$(CC) $^ $(LIBS) -o $@

$(DEBUG): $(DEBUG_OBJECTS)
	@mkdir -p $(@D)
	$(CC) $(DEBUG_FLAGS) $^ $(LIBS) -o $@

$(MOCK): $(MOCK_OBJECTS)
	@mkdir -p $(@D)
	$(CC) $(DEBUG_FLAGS) $^ -o $@

$(RELEASE_OBJDIR)/%.o: %.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -O2 -I. -MMD -MP -c $< -o $@

$(DEBUG_OBJDIR)/%.o: %.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) $(DEBUG_FLAGS) -I. -MMD -MP -c $< -o $@

-include $(RELEASE_OBJECTS:.o=.d) $(DEBUG_OBJECTS:.o=.d) $(MOCK_OBJECTS:.o=.d)

run-debug:
	BUILD="$(BUILD)" debug/launch.sh "$(WORKSPACE)"

# The command is a two-line wrapper around debug/launch.sh, so it always runs the code you last edited.
# An existing file is replaced only if it is a launcher installed by this Makefile.
install-debug: debug
	@mkdir -p "$(BINDIR)"
	@if [ -L "$(LAUNCHER)" ] || { [ -e "$(LAUNCHER)" ] && ! grep -qxF '$(MARKER)' "$(LAUNCHER)"; }; then \
		echo "$(LAUNCHER) exists and was not installed by this Makefile" >&2; exit 1; fi
	@printf '%s\n' '#!/bin/sh' '$(MARKER)' 'BUILD="$(BUILD)" exec "$(CURDIR)/debug/launch.sh" "$$@"' > "$(LAUNCHER).tmp"
	@chmod 755 "$(LAUNCHER).tmp" && mv "$(LAUNCHER).tmp" "$(LAUNCHER)"
	@echo "$(LAUNCHER)"

uninstall-debug:
	@if [ -f "$(LAUNCHER)" ] && ! [ -L "$(LAUNCHER)" ] && grep -qxF '$(MARKER)' "$(LAUNCHER)"; then \
		rm "$(LAUNCHER)" && echo "removed $(LAUNCHER)"; else echo "no c2si-debug launcher from this Makefile in $(BINDIR)"; fi

clean:
	rm -rf $(RELEASE_OBJDIR) $(RELEASE) $(DEBUG_DIR)
