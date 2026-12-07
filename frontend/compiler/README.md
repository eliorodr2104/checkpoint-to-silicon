# Compiler front end

Run `make` from the repository root to build the Checkpoint to Silicon (C2Si) CLI. `build/c2si` and the compatibility command `build/modelc` invoke the same executable.

```sh
build/c2si --help
build/c2si inspect MODEL_DIR
build/c2si compile MODEL_DIR -o OUTPUT --budget BYTES
```

The command implementation lives in [src/main.c](../../src/main.c). The chat client that runs a compiled executable lives in [frontend/chat](../chat).
