// Debug backend for the terminal chat. It speaks the same wire protocol as frontend/chat/session.py but runs
// no model: it thinks for a moment, then answers with what you typed. Started by the TUI in place of the
// Python interpreter, so it ignores its arguments.
#include "core/platform.h"

#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>
#include <time.h>

#include "backend/wire.h"

enum { MAX_GIB = 16, NATIVE_CONTEXT = 32768, THINK_MS = 400, WORD_MS = 60 };

static char effort[16] = "low";
static unsigned long long ram_gib = 4, context = 8192, output = 4096, used;

static void sleep_ms(long ms)
{
    const struct timespec delay = {ms / 1000, (ms % 1000) * 1000000L};
    nanosleep(&delay, NULL);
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

static void respond(const char *prompt)
{
    if (!strcmp(prompt, LONG_PROMPT)) prompt = LONG_REPLY;
    const size_t words = count_words(prompt);
    if (strcmp(effort, "none")) {
        char thought[96];
        send_text("THINK", "");  // shows "Thinking…" before any text
        send_text("THINK", "Reading the message. ");
        sleep_ms(THINK_MS);
        snprintf(thought, sizeof(thought), "It has %zu word%s. ", words, words == 1 ? "" : "s");
        send_text("THINK", thought);
        sleep_ms(THINK_MS);
        send_text("THINK", "Nothing to compute, so I will repeat it back.");
        sleep_ms(THINK_MS);
    }
    send_text("TEXT", "You said: ");
    for (const char *p = prompt; *p;) {
        size_t n = strcspn(p, " ");
        if (p[n] == ' ') n++;  // cut after spaces only, so UTF-8 sequences stay whole
        send_frame("TEXT", p, n);
        p += n;
        sleep_ms(WORD_MS);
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
    send_text("READY", "Mock model · debug build, no model");
    send_settings();
    send_context();
    char *line = NULL;
    size_t capacity = 0;
    ssize_t length;
    while ((length = getline(&line, &capacity, stdin)) > 0) {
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
