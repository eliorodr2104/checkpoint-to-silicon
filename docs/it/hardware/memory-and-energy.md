# Memoria ed energia

[English](../../en/hardware/memory-and-energy.md) · **Italiano** · [Español VE](../../es-VE/hardware/memory-and-energy.md)

Su Apple Silicon, CPU, GPU e acceleratori condividono il sistema di memoria. Dimensione dei pesi impacchettati, byte letti per passo, memoria residente e budget descrivono costi diversi. Gli esperti su disco aggiungono operazioni di I/O esplicite. Le allocazioni di KV e scratch variano con la richiesta. Il runtime le contabilizza in `MODEL_MEMORY`. `METRICS` riporta RSS, byte compressi e budget configurato. [Contabilità della memoria](../../../runtime/native.c), [layout della cache](../runtime/context-and-cache.md)

## Cosa misurano i contatori

- `MODEL_PROFILE=1` aggiunge tempi e contatori della memoria virtuale del processo. Su XNU il contatore dei major fault usato qui conta i page-in. I minor fault e le letture esplicite degli esperti hanno contatori separati. Memoria residente e compressa, fault e byte letti dal file degli esperti rispondono a domande diverse. [Implementazione delle metriche](../../../runtime/native.c)
- L’energia del processo arriva da `ri_energy_nj`. Quella GPU arriva dal canale di sistema IOReport, dove disponibile. Il rapporto tra joule misurati e token della fase dà l’energia per token. Questa contabilità copre i canali del processo e della GPU. Il consumo alla presa e l’energia dei singoli componenti richiedono misure dedicate. [Contabilità del benchmark](../../../src/eval/bench.c), [strumento per l’energia](../../../tools/energy.c)

## Un confronto misurato

Questi risultati storici riguardano una build Qwen2.5-0.5B su M4 base. L’energia include i canali del processo e della GPU riportati dalla prova.

| Carico | Percorso | Token/s | mJ/token |
| --- | --- | ---: | ---: |
| Decode | NEON | 235 | 56,7 |
| Decode | Metal | 128 | 64,9 |
| Prefill a 512 token | SME | 2.460 | 3,26 |
| Prefill a 512 token | Metal | 3.350 | 4,4–4,9 |

In questa prova il prefill più veloce ha consumato più energia per token. Il risultato dipende da carico, backend e attività del sistema. Per una verifica locale della memoria, prepara `tokens.txt` nel formato `COUNT ID ...` con abbastanza token per entrambe le fasi e controlla `METRICS`.

```sh
MODEL_MEMORY=2G MODEL_PROFILE=1 "$BIN" bench 32 < tokens.txt
```

I 2 GiB sono un esempio per binari che rientrano nel budget. Nei confronti registra prompt nuovi e riusati, cap esatto e canali energetici disponibili. [Risultati M4](../../measurements/evidence.md), [profiling](../../../runtime/native.c)
