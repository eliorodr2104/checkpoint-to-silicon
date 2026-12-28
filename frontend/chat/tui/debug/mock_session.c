// Debug backend for the terminal chat. It speaks the same wire protocol as frontend/chat/session.py but runs
// no model: it thinks for a moment, then answers with what you typed. Started by the TUI in place of the
// Python interpreter, so it ignores its arguments.
//
// Prompts with a special answer: "long" (a reply long enough to stop), "confirm" (a write that asks first),
// "tools" (a turn with several tool calls, long output, a failure and an approval), "status" (reports every
// value of the STATUS frame, as a reply of a model with experts and a KV cache on disk does), "markdown" (an
// answer with every Markdown element, the color markup and terminal escape sequences that must not get through),
// "many" (3000 lines, to scroll). COMPACT answers with a notice and a smaller context, NEW with an empty one.
#include "core/platform.h"

#include <poll.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include "backend/wire.h"

enum { MAX_GIB = 16, NATIVE_CONTEXT = 32768, THINK_MS = 400, WORD_MS = 60 };

static char effort[16] = "low";
static unsigned long long ram_gib = 4, context = 8192, output = 4096, used;

// What the interface asked for while a reply was streaming.
static bool stop_requested, quit_requested;
static char answer;  // 'Y' or 'N' once a confirmation was answered

// Reads the frames that arrived during a reply. stdin is unbuffered, so poll() sees everything that is waiting.
static void read_requests(void)
{
    static char *line;
    static size_t capacity;
    struct pollfd input = {STDIN_FILENO, POLLIN, 0};
    while (poll(&input, 1, 0) > 0 && (input.revents & POLLIN)) {
        ssize_t length = getline(&line, &capacity, stdin);
        char *verb, *payload;
        size_t size;
        if (length <= 0) { quit_requested = true; return; }
        if (line[length - 1] == '\n') line[--length] = '\0';
        if (!wire_decode(line, (size_t)length, &verb, &payload, &size)) continue;
        if (!strcmp(verb, "STOP")) stop_requested = true;
        if (!strcmp(verb, "QUIT")) quit_requested = true;
        if (!strcmp(verb, "YES") || !strcmp(verb, "NO")) answer = verb[0];
    }
}

// Sleeps ms, in short steps so that a STOP ends the wait. Returns true if the reply must end. A QUIT is kept
// for the main loop, so a reply that was already requested still finishes.
static bool pause_ms(long ms)
{
    for (; ms > 0; ms -= 10) {
        read_requests();
        if (stop_requested) return true;
        const struct timespec step = {0, 10 * 1000000L};
        nanosleep(&step, NULL);
    }
    return false;
}

static void send_frame(const char *verb, const char *text, size_t size)
{
    printf("%s\t", verb);
    for (size_t i = 0; i < size; i++) printf("%02x", (unsigned char)text[i]);
    putchar('\n');
    fflush(stdout);
}

static void send_text(const char *verb, const char *text)
{
    send_frame(verb, text, strlen(text));
}

static void send_settings(void)
{
    char wire[128];
    const int n = snprintf(wire, sizeof(wire), "effort %s none,low,high\nram %llu %d\ncontext %llu %d\noutput %llu",
                           effort, ram_gib << 30, MAX_GIB, context, NATIVE_CONTEXT, output);
    send_frame("SETTINGS", wire, (size_t)n);
}

static void send_context(void)
{
    char wire[64];
    const int n = snprintf(wire, sizeof(wire), "%llu %llu", used, context);
    send_frame("CONTEXT", wire, (size_t)n);
}

static void apply_setting(const char *request)
{
    char field[16] = "", value[32] = "";
    unsigned long long number = 0;
    if (sscanf(request, "%15s %31s", field, value) == 2) number = strtoull(value, NULL, 10);
    if (!strcmp(field, "effort") && (!strcmp(value, "none") || !strcmp(value, "low") || !strcmp(value, "high")))
        strcpy(effort, value);
    else if (!strcmp(field, "ram") && number >= 1 && number <= MAX_GIB) ram_gib = number;
    else if (!strcmp(field, "context") && number >= 128 && number <= NATIVE_CONTEXT) context = number;
    else if (!strcmp(field, "output") && number >= 1 && number <= NATIVE_CONTEXT) output = number;
    else send_text("ERROR", "Invalid local setting");
    send_settings();
    send_context();
    send_text("DONE", "");
}

static size_t count_words(const char *text)
{
    size_t words = 0;
    for (bool inside = false; *text; text++) {
        const bool space = *text == ' ' || *text == '\n';
        if (!space && !inside) words++;
        inside = !space;
    }
    return words;
}

// "long" is answered with this text, so a reply lasts long enough to stop it or to change settings meanwhile.
#define LONG_PROMPT "long"
#define LONG_REPLY "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen " \
                   "seventeen eighteen nineteen twenty twentyone twentytwo twentythree twentyfour twentyfive twentysix " \
                   "twentyseven twentyeight twentynine thirty thirtyone thirtytwo thirtythree thirtyfour thirtyfive " \
                   "thirtysix thirtyseven thirtyeight thirtynine forty"

// A stopped reply keeps what was sent and ends the turn, like the real backend does.
static void end_stopped(void)
{
    send_text("NOTICE", "Stopped. Send “Continue” to resume from the visible answer.");
    send_text("DONE", "");
}

// "confirm" asks to approve a write first, like a workspace tool does, then reports the answer.
#define CONFIRM_PROMPT "confirm"

// Asks to approve a write, like a workspace tool does. Returns false if the reply was stopped meanwhile.
static bool ask_to_write(void)
{
    answer = 0;
    send_text("TOOL", "write\tnotes.md");
    send_text("CONFIRM", "mock-nonce\n--- a/notes.md\n+++ b/notes.md\n-teh\n+hello");
    while (!answer && !quit_requested && !pause_ms(10)) {}
    // The result and the end follow the answer, a declined one too.
    send_text("TOOLOUT", answer == 'Y' ? "Wrote notes.md (6 bytes)." : "Write declined.");
    send_text("TOOLEND", answer == 'Y' ? "ok" : "declined");
    return !stop_requested;
}

static void confirm_then_answer(void)
{
    (void)ask_to_write();  // a stop declines first, so the answer is known either way
    send_text("TEXT", answer == 'Y' ? "Saved" : "Declined");
    if (pause_ms(300)) { end_stopped(); return; }
    send_text("DONE", "");
}

#define STATUS_PROMPT "status"
#define STATS_ALL "   Reused 702 tok   First token 1.2 s"
#define STATUS_ALL "\nprompt_tokens 811\nreused_tokens 702\nttft_ms 1240\nsme on\nssd_wait_ms 420\ncache_hit_pct 87" \
                   "\nkv_hot_bytes 1073741824\nkv_cold_bytes 2505397589"

// The numbers of a finished reply, for people and for the interface.
static void send_stats(size_t prefill, size_t decode, bool all)
{
    char stats[256];
    snprintf(stats, sizeof(stats), "Prefill %zu tok · 128.0 tok/s   Decode %zu tok · 16.0 tok/s%s", prefill, decode,
             all ? STATS_ALL : "");
    send_text("STATS", stats);
    snprintf(stats, sizeof(stats), "prefill_tps 128.0\ndecode_tps 16.0%s", all ? STATUS_ALL : "");
    send_text("STATUS", stats);
}

#define TOOLS_PROMPT "tools"

// A tool call with its output. Returns true if the reply must end.
static bool run_tool(const char *call, const char *output, const char *end, long ms)
{
    send_text("TOOL", call);
    if (pause_ms(ms)) return true;
    if (output) send_text("TOOLOUT", output);
    if (end) send_text("TOOLEND", end);
    return false;
}

static void use_tools(void)
{
    char listing[2048] = "";
    for (int i = 1; i <= 30; i++) {
        char line[64];
        snprintf(line, sizeof(line), "%sline %d of src/main.c", i > 1 ? "\n" : "", i);
        strcat(listing, line);
    }
    send_text("TEXT", "I will look at the project first.");
    if (run_tool("ls\t.", "README.md\nnotes.md\nsrc/", "ok", 300) ||
        run_tool("read\tsrc/main.c", listing, NULL, 500) ||  // ends when the next frame arrives
        run_tool("edit\tsrc/main.c", "Error: oldText was not found in src/main.c.", "error", 700) || !ask_to_write()) {
        end_stopped();
        return;
    }
    if (pause_ms(300)) { end_stopped(); return; }  // the model reads the result
    send_text("TEXT", answer == 'Y' ? "Fixed the typo in notes.md." : "Left notes.md as it was.");
    send_stats(120, 24, false);
    send_text("DONE", "");
}

// The speed while the reply streams, as the STATUS frame reports it a few times a second.
static void send_speed(size_t words)
{
    char speed[64];
    snprintf(speed, sizeof(speed), "decode_tps %.1f", 14.0 + (double)(words % 5) / 2);
    send_text("STATUS", speed);
}

// Every Markdown element the transcript draws, then text that tries to drive the terminal: an SGR sequence, a
// C1 CSI, a bell, a bidi override and a carriage return. All of it must reach the screen as plain characters.
static const char *const MARKDOWN[] = {
    "# Report\n", "Some **bold**, *italic*, `code` and a [link](https://example.com).\n",
    "## Steps\n", "- first item\n", "  - nested item\n", "                                        - deep item\n", "1. numbered\n", "> a quoted line\n", "---\n",
    "```python\n", "def main():\n", "    return 42\n", "```\n",
    "| name | value |\n", "|---|---|\n", "| alpha | 1 |\n", "| beta | 22 |\n",
    "{success}All tests passed{/} and {danger}one failure{/}, {bogus}not a color{/}.\n",
    "Palette names: {yellow}yellow{/} and {cyan}cyan{/}.\n",
    "Escape: \x1b[31mRED\x1b[0m C1: \xc2\x9b" "2J bell: \x07 bidi: \xe2\x80\xae" "evil\r done.",
};

static void send_markdown(void)
{
    for (size_t i = 0; i < sizeof(MARKDOWN) / sizeof(*MARKDOWN); i++) {
        send_text("TEXT", MARKDOWN[i]);
        if (pause_ms(WORD_MS)) { end_stopped(); return; }
    }
    send_text("DONE", "");
}

static void send_many(void)
{
    char line[64];
    for (int i = 1; i <= 3000; i++) {
        snprintf(line, sizeof(line), "line %d of many\n", i);
        send_text("TEXT", line);
    }
    send_text("DONE", "");
}

// /compact: the real session summarizes the conversation with the model; this one only shrinks the count.
static void compact(void)
{
    if (pause_ms(300)) { end_stopped(); return; }
    used /= 4;
    send_text("NOTICE", "Summarized the earlier conversation to free context.");
    send_context();
    send_text("DONE", "");
}

static void respond(const char *prompt)
{
    if (!strcmp(prompt, LONG_PROMPT)) prompt = LONG_REPLY;
    stop_requested = false;
    if (!strcmp(prompt, CONFIRM_PROMPT)) { confirm_then_answer(); return; }
    if (!strcmp(prompt, TOOLS_PROMPT)) { use_tools(); return; }
    if (!strcmp(prompt, "markdown")) { send_markdown(); return; }
    if (!strcmp(prompt, "many")) { send_many(); return; }
    const size_t words = count_words(prompt);
    if (strcmp(effort, "none")) {
        char thought[96];
        send_text("THINK", "");  // shows "Thinking…" before any text
        send_text("THINK", "Reading the message. ");
        if (pause_ms(THINK_MS)) { end_stopped(); return; }
        snprintf(thought, sizeof(thought), "It has %zu word%s. ", words, words == 1 ? "" : "s");
        send_text("THINK", thought);
        if (pause_ms(THINK_MS)) { end_stopped(); return; }
        send_text("THINK", "Nothing to compute, so I will repeat it back.");
        if (pause_ms(THINK_MS)) { end_stopped(); return; }
    }
    send_text("TEXT", "You said: ");
    size_t sent = 0;
    for (const char *p = prompt; *p;) {
        size_t n = strcspn(p, " ");
        if (p[n] == ' ') n++;  // cut after spaces only, so UTF-8 sequences stay whole
        send_frame("TEXT", p, n);
        p += n;
        if (++sent % 8 == 0) send_speed(sent);
        if (pause_ms(WORD_MS)) { end_stopped(); return; }
    }
    used += strlen(prompt) / 4 + 1 + words;
    if (used > context) used = context;
    send_context();
    send_stats(words + 1, words + 2, !strcmp(prompt, STATUS_PROMPT));
    send_text("DONE", "");
}

// Begins a conversation: at the start and on NEW.
static void start(void)
{
    used = 0;
    send_text("READY", "Mock model · file tools (mock)");
    send_settings();
    send_context();
    // What session.py finds in pi's folders: a prompt template and a skill. Typed, they come back as "You said".
    send_text("COMMANDS", "review\tReview the staged changes [focus]\nskill:pdf-tools\tExtract text and tables from PDF files");
}

int main(void)
{
    setvbuf(stdin, NULL, _IONBF, 0);
    start();
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length;
    while (!quit_requested && (length = getline(&line, &capacity, stdin)) > 0) {
        if (line[length - 1] != '\n') break;
        line[--length] = '\0';
        char *verb, *payload;
        size_t size;
        if (!wire_decode(line, (size_t)length, &verb, &payload, &size)) continue;
        payload[size] = '\0';
        if (!strcmp(verb, "QUIT")) break;
        if (!strcmp(verb, "SEND")) respond(payload);
        else if (!strcmp(verb, "SET")) apply_setting(payload);
        else if (!strcmp(verb, "COMPACT")) { stop_requested = false; compact(); }
        else if (!strcmp(verb, "NEW")) { start(); send_text("DONE", ""); }
    }
    free(line);
    return 0;
}
