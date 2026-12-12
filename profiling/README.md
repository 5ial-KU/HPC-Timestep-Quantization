# GPU profiling traces

The six `.json.gz` files contain the original PyTorch profiling data. `manifest.csv` lists each trace and the SHA-256 checksum of the uncompressed JSON.

To open a trace, decompress it first:

```bash
gzip -dc profiling/fp8_compiled.json.gz > fp8_trace.json
```

Open the JSON file in Perfetto. The traces were collected for the deployment benchmarks, not for every joint schedule.
