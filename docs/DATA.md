# Data Acquisition and Provenance

The repository excludes packet captures and databases. Rebuild the corrected
MCFP database locally or set `TRAFFIC_DB_PATH` to an independently obtained,
compatible frozen snapshot.

## Rebuild from public captures

```bash
python run_all.py --phase 0 --acquisition-scope corrected_mcfp

export SOURCE_DB="$PWD/data/traffic_corrected_primary.db"
export TRAFFIC_DB_PATH="$SOURCE_DB"

python run_all.py --phase 1 --rebuild-db \
  --extraction-scope mcfp \
  --max-pcap-packets 0

python scripts/audit_corrected_support.py \
  --database "$SOURCE_DB" \
  --output results/corrected_support_audit.json
```

Stop if acquisition, checksums, extraction, or the support audit fails. The
primary audit requires exactly five accepted captures and sufficient support
for both policy classes in every capture.

## Freeze each protocol environment

The provenance tool refuses a dirty Git tree by default. Commit the exact code
before creating publication artifacts.

```bash
python scripts/capture_reproducibility_manifest.py \
  --run-id corrected_environment_minimal5_v1 \
  --database "$SOURCE_DB" \
  --openai-api-path responses \
  --api-replicates 5 \
  --memory-family-mode neutral

python scripts/capture_reproducibility_manifest.py \
  --run-id corrected_environment_mercury3_v1 \
  --database "$SOURCE_DB" \
  --openai-api-path responses \
  --api-replicates 3 \
  --memory-family-mode neutral

python scripts/capture_reproducibility_manifest.py \
  --run-id corrected_environment_phase8_v1 \
  --database "$SOURCE_DB" \
  --openai-api-path responses \
  --api-replicates 3 \
  --memory-family-mode neutral
```

Use the matching generated `results/reproducibility/*.database.sqlite` through
`TRAFFIC_DB_PATH` for each run. These snapshots and their manifests are local
evidence and are ignored by Git.

## Label scope

A positive record involves the documented infected host and lies entirely
after the audited infection boundary. This is a host/time policy proxy, not
connection-level forensic truth. The split is source-balanced and
capture-held-out within MCFP; it is not cross-network evaluation.
