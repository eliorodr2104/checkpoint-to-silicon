// Debug backend for the terminal chat. It speaks the same wire protocol as frontend/chat/session.py but runs
// no model: it thinks for a moment, then answers with what you typed. Started by the TUI in place of the
// Python interpreter, so it ignores its arguments.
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

static void confirm_then_answer(void)
{
    answer = 0;
    send_text("CONFIRM", "mock-nonce\n--- a/file\n+++ b/file\n+hello");
    while (!answer && !quit_requested && !pause_ms(10)) {}
    send_text("TEXT", answer == 'Y' ? "Saved" : "Declined");
    if (pause_ms(300)) { end_stopped(); return; }
    send_text("DONE", "");
}

static void respond(const char *prompt)
{
    if (!strcmp(prompt, LONG_PROMPT)) prompt = LONG_REPLY;
    stop_requested = false;
    if (!strcmp(prompt, CONFIRM_PROMPT)) { confirm_then_answer(); return; }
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
    for (const char *p = prompt; *p;) {
        size_t n = strcspn(p, " ");
        if (p[n] == ' ') n++;  // cut after spaces only, so UTF-8 sequences stay whole
        send_frame("TEXT", p, n);
        p += n;
        if (pause_ms(WORD_MS)) { end_stopped(); return; }
    }
    used += strlen(prompt) / 4 + 1 + words;
    if (used > context) used = context;
    send_context();
    char stats[96];
    snprintf(stats, sizeof(stats), "Prefill %zu tok · 128.0 tok/s   Decode %zu tok · 16.0 tok/s", words + 1, words + 2);
    send_text("STATS", stats);
    send_text("DONE", "");
}

int main(void)
{
    setvbuf(stdin, NULL, _IONBF, 0);
    send_text("READY", "Mock model · debug build, no model");
    send_settings();
    send_context();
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
    }
    free(line);
    return 0;
}
