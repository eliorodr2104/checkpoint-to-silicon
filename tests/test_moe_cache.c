#include <assert.h>
#include <dirent.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/wait.h>

#include "../src/analysis/moe.c"

int main(int argc, char **argv)
{
    assert(argc == 2);
    char *directory = path_join(argv[1], "sensitivity.XXXXXX");
    assert(mkdtemp(directory));
    char *file = path_join(directory, "sensitivity.json");
    double errors[EXPERT_WIDTHS] = {NAN, 1, 0.5, 0.25, 0.125}, kappa = 2, residual = 0.25;
    uint32_t uses = 7;
    struct moe_sensitivity table = {.layers = 1, .experts = 1, .errors = errors, .uses = &uses,
                                    .kappa = &kappa, .residual = &residual, .weighting = 1, .prior = 0.5};
    moe_save(file, "previous", &table);
    size_t before_size, after_size;
    char *before = read_text(file, &before_size);
    assert(before_size > 64);

    uses = 11;
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        const struct rlimit limit = {64, 64};
        if (signal(SIGXFSZ, SIG_IGN) == SIG_ERR || setrlimit(RLIMIT_FSIZE, &limit)) _exit(70);
        moe_save(file, "replacement", &table);
        _exit(71);
    }
    int status;
    assert(waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 1);
    char *after = read_text(file, &after_size);
    assert(before_size == after_size && !memcmp(before, after, before_size));
    free(after);

    FILE *old = fopen(file, "r");
    assert(old);
    moe_save(file, "replacement", &table);
    char *snapshot = checked_malloc(before_size);
    assert(fread(snapshot, 1, before_size, old) == before_size && !memcmp(before, snapshot, before_size));
    assert(fclose(old) == 0);
    free(snapshot), free(before);
    uses = 0, errors[0] = 0, errors[EXPERT_WIDTHS - 1] = 0, kappa = 0;
    assert(!moe_load(file, "previous", &table));
    assert(moe_load(file, "replacement", &table));
    assert(uses == 11 && isnan(errors[0]) && errors[EXPERT_WIDTHS - 1] == 0.125 && kappa == 2);

    DIR *dir = opendir(directory);
    assert(dir);
    for (struct dirent *entry; (entry = readdir(dir));)
        assert(strncmp(entry->d_name, "sensitivity.json.", strlen("sensitivity.json.")));
    assert(closedir(dir) == 0 && unlink(file) == 0);
    assert(rmdir(directory) == 0);
    free(directory), free(file);
    puts("Pooled sensitivity: failed writes preserve the old JSON; successful replacement loads and leaves no temporary file");
}
