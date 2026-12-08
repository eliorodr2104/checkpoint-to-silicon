# C2Si terminal chat: C17 and the system ncurses, nothing else.
# Standalone:  make -C frontend/chat/tui          builds ../../../build/chat-ui
# Elsewhere:   make -C frontend/chat/tui BUILD=/some/dir
CC      := xcrun clang
CFLAGS  := -std=c17 -O2 -Wall -Wextra -Werror
BUILD   ?= $(abspath $(CURDIR)/../../../build)
OUT     := $(BUILD)/chat-ui
OBJDIR  := $(BUILD)/chat-ui.obj

SOURCES := $(wildcard *.c */*.c)
OBJECTS := $(SOURCES:%.c=$(OBJDIR)/%.o)

.PHONY: all clean
all: $(OUT)

$(OUT): $(OBJECTS)
	@mkdir -p $(@D)
	$(CC) $(OBJECTS) -lncurses -o $@

$(OBJDIR)/%.o: %.c Makefile
	@mkdir -p $(@D)
	$(CC) $(CFLAGS) -I. -MMD -MP -c $< -o $@

-include $(OBJECTS:.o=.d)

clean:
	rm -rf $(OBJDIR) $(OUT)
