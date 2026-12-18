"""Build the ONT Visium HD SUP 8-um dataset. Python 3.10+.
Install: python -m pip install pod5==0.3.23 duckdb bamnostic pillow h5py
Run: python prepare_pbc44593.py --help
Views: samples (one row/bin), reads (all tissue matches), training_reads
(single observed BAM record per parent, uniquely assigned non-target gene).
Signal is parent-read pA. Image patches are on-demand hires PNG crops.
"""
import argparse
import gzip
import json
import struct
import subprocess
import tempfile
import urllib.request
from pathlib import Path

import bamnostic
from bamnostic.bgzf import BgzfWriter
import duckdb
import h5py
import numpy as np
from PIL import Image
import pod5
import pyarrow as pa

BASE = "https://ont-open-data.s3.amazonaws.com/visium_hd_2025.06/"
SPATIAL = (
    BASE + "spaceranger/sup/HD_Adult_Mouse_Brain/binned_outputs/square_008um/spatial/"
)
EOF_BLOCK = bytes.fromhex("1f8b08040000000000ff0600424302001b0003000000000000000000")


def stamp(path):
    s = path.stat()
    return [str(path.resolve()), s.st_size, s.st_mtime_ns]


def spatial_asset(root, output, name, explicit):
    if explicit:
        return explicit.absolute()
    for path in (root / name, output / name):
        if path.is_file():
            return path.resolve()
    path = output / name
    with tempfile.NamedTemporaryFile(dir=output, delete=False) as handle:
        tmp = Path(handle.name)
    try:
        urllib.request.urlretrieve(SPATIAL + name, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return path.resolve()


def exact(stream, count):
    if count < 0:
        raise ValueError("Invalid BAM record size")
    data = stream.read(count)
    if len(data) != count:
        raise EOFError("Incomplete BAM")
    return data


def copy_bam_header(inp, out):
    def copy_int():
        raw = exact(inp, 4)
        out.write(raw)
        return struct.unpack("<i", raw)[0]

    if exact(inp, 4) != b"BAM\x01":
        raise ValueError("Invalid BAM header")
    out.write(b"BAM\x01")
    out.write(exact(inp, copy_int()))
    for _ in range(copy_int()):
        out.write(exact(inp, copy_int()))
        copy_int()


def subset_bam(source, destination, parents):
    """Decode only records for downloaded parents; stream all others past once."""
    seen = {}
    with gzip.open(source, "rb") as inp, BgzfWriter(str(destination)) as out:
        copy_bam_header(inp, out)
        while size := inp.read(4):
            record = exact(inp, struct.unpack("<i", size)[0])
            name = record[32 : 31 + record[8]]
            uid = name.split(b"_", 1)[0]
            if uid in parents:
                seen[uid] = seen.get(uid, 0) + 1
                out.write(size + record)
    return seen


def insert_arrow(db, table, rows):
    if rows:
        batch = pa.Table.from_pylist(rows)
        db.register("incoming_rows", batch)
        db.execute(f"INSERT INTO {table} BY NAME SELECT * FROM incoming_rows")
        db.unregister("incoming_rows")
        rows.clear()


def build_labels(db, matrix, positions, targets, scale):
    db.execute(
        """CREATE TABLE labels(bin_id VARCHAR PRIMARY KEY, x INTEGER, y INTEGER,
                  total_umi BIGINT, target_umi BIGINT[], target_log1p DOUBLE[])"""
    )
    allowed = set()
    with h5py.File(matrix) as h:
        m = h["matrix"]
        names = m["features/name"].asstr()[:]
        ids = m["features/id"].asstr()[:]
        indices = []
        for name in targets:
            found = np.flatnonzero((names == name) | (ids == name))
            if len(found) != 1:
                raise ValueError(f"Missing or ambiguous target: {name}")
            indices.append(found[0])
        blocked = set(indices)
        blocked_names = set(names[indices]) | set(ids[indices])
        for i in range(len(names)):
            if i not in blocked:
                allowed.update((names[i], ids[i]))
        allowed.difference_update(blocked_names)
        db.execute("CREATE TABLE allowed_gene(gene VARCHAR PRIMARY KEY)")
        batch = pa.table({"gene": sorted(allowed)})
        db.execute("INSERT INTO allowed_gene SELECT * FROM batch")
        ptr = m["indptr"][:]
        for start in range(0, len(ptr) - 1, 8192):
            stop = min(start + 8192, len(ptr) - 1)
            edges = ptr[start : stop + 1].astype(np.int64)
            lo, hi = edges[0], edges[-1]
            val = m["data"][lo:hi]
            row = m["indices"][lo:hi]
            col = np.repeat(np.arange(stop - start), np.diff(edges))
            total = np.bincount(col, weights=val, minlength=stop - start).astype(
                np.int64
            )
            counts = []
            for i in indices:
                mask = row == i
                counts.append(
                    np.bincount(col[mask], weights=val[mask], minlength=stop - start)
                )
            counts = np.stack(counts, axis=1).astype(np.int64)
            norm = np.log1p(10000 * counts / np.maximum(1, total[:, None]))
            batch = pa.table(
                {
                    "barcode": m["barcodes"].asstr()[start:stop].tolist(),
                    "total_umi": total,
                    "target_umi": counts.tolist(),
                    "target_log1p": norm.tolist(),
                }
            )
            if start == 0:
                db.execute(
                    """CREATE TEMP TABLE pos AS SELECT barcode,
                    CAST(round(pxl_col_in_fullres * ?) AS INTEGER) AS x,
                    CAST(round(pxl_row_in_fullres * ?) AS INTEGER) AS y
                    FROM read_parquet(?) WHERE in_tissue=1""",
                    [scale, scale, str(positions)],
                )
            db.execute(
                """INSERT INTO labels SELECT barcode,x,y,total_umi,target_umi,target_log1p
                          FROM batch JOIN pos USING(barcode) WHERE total_umi>0"""
            )
    db.execute("DROP TABLE pos")


def add_files(db, paths, bam, mapping, output):
    parents = {}
    files = []
    for path in paths:
        signature = stamp(path)
        with pod5.Reader(path) as reader:
            for uid in reader.read_ids:
                key = str(uid).encode("ascii")
                if key in parents:
                    raise ValueError(f"Duplicate parent UUID in this POD5 batch: {uid}")
                parents[key] = str(path)
            files.append((*signature, reader.num_reads))
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        subset = Path(tmp) / "selected.bam"
        seen = subset_bam(bam, subset, parents)
        db.execute(
            "CREATE TEMP TABLE stage AS SELECT * EXCLUDE(bin_id) FROM reads LIMIT 0"
        )
        rows = []
        with bamnostic.AlignmentFile(str(subset), "rb") as stream:
            for r in stream:
                if r.flag & 0x904:
                    continue
                tags = dict(r.get_tags())
                cb = tags.get("CB", "")
                if not cb.startswith("s_002um_") or not r.query_sequence:
                    continue
                uid = r.query_name.split("_", 1)[0]
                key = uid.encode("ascii")
                rows.append(
                    dict(
                        parent_uuid=uid,
                        pod5_file=parents[key],
                        bam_read=r.query_name,
                        sequence=r.query_sequence,
                        barcode_2um=cb,
                        gene=tags.get("GN", ""),
                        umi=tags.get("UB", ""),
                        chrom=r.reference_name,
                        start0=r.reference_start,
                        cigar=r.cigarstring,
                        reverse=r.is_reverse,
                        parent_records=seen[key],
                    )
                )
                if len(rows) >= 4096:
                    insert_arrow(db, "stage", rows)
        insert_arrow(db, "stage", rows)
    db.execute(
        """INSERT INTO reads BY NAME SELECT stage.*, labels.bin_id
                  FROM stage JOIN read_parquet(?) m ON barcode_2um=m.square_002um
                  JOIN labels ON labels.bin_id=m.square_008um""",
        [str(mapping)],
    )
    db.execute("DROP TABLE stage")
    for path, signature in zip(paths, files):
        if stamp(path) != list(signature[:3]):
            raise RuntimeError(f"POD5 changed while reading: {path}")
    db.executemany("INSERT INTO files VALUES (?,?,?,?)", files)


COMPLEMENT = str.maketrans("ACGTRYKMSWBDHVN", "TGCAYRMKSWVHDBN")


def oriented(seq, reverse):
    seq = seq.upper()
    return seq.translate(COMPLEMENT)[::-1] if reverse else seq


def reconcile(db, calls):
    # Keep UUIDs only in Python. Sequence data stays in DuckDB.
    parents = set()
    cursor = db.execute("SELECT DISTINCT parent_uuid FROM reads")
    while batch := cursor.fetchmany(8192):
        parents.update(uid for (uid,) in batch)
    del batch
    db.execute("DROP TABLE IF EXISTS calls_stage")
    db.execute("CREATE TABLE calls_stage(uid VARCHAR, sequence VARCHAR, is_split BOOLEAN)")
    rows = []
    with subprocess.Popen(
        ["samtools", "view", "-@", "4", "-F", "2304", str(calls)],
        stdout=subprocess.PIPE, text=True, encoding="ascii",
    ) as process:
        for scanned, line in enumerate(process.stdout, 1):
            if scanned % 2_000_000 == 0:
                print(f"Scanned {scanned:,} primary BAM records", flush=True)
            fields = line.rstrip("\n").split("\t")
            name = fields[0]
            parent = next((tag[5:] for tag in fields[11:] if tag.startswith("pi:Z:")), None)
            if parent in parents and parent != name:
                rows.append(dict(uid=parent, sequence=None, is_split=True))
            if name in parents and fields[9] != "*":
                rows.append(dict(uid=name, sequence=oriented(fields[9], int(fields[1]) & 16), is_split=False))
            if len(rows) >= 8192:
                insert_arrow(db, "calls_stage", rows)
        if process.wait():
            raise RuntimeError("samtools view failed")
    insert_arrow(db, "calls_stage", rows)
    del parents
    db.execute("BEGIN")
    db.execute("DROP TABLE IF EXISTS calls_audit")
    db.execute("DROP TABLE IF EXISTS calls_inserts")
    db.execute("""
        CREATE TEMP TABLE joined_calls AS
        WITH calls AS (
            SELECT uid, count(sequence) AS n, any_value(sequence) AS query,
                   bool_or(is_split) AS split
            FROM calls_stage GROUP BY uid
        ), oriented_reads AS (
            SELECT r.*, count(*) OVER (PARTITION BY parent_uuid) AS n_tagged,
                CASE WHEN reverse THEN reverse(translate(upper(sequence),
                    'ACGTRYKMSWBDHVN','TGCAYRMKSWVHDBN'))
                    ELSE upper(sequence) END AS insert_seq
            FROM reads r
        )
        SELECT r.parent_uuid,r.bam_read,r.parent_records,coalesce(c.n,0) AS n,
            c.split,r.n_tagged,r.insert_seq,c.query,
            instr(c.query,r.insert_seq) AS pos
        FROM oriented_reads r LEFT JOIN calls c ON c.uid=r.parent_uuid
    """)
    db.execute("""
        CREATE TABLE calls_audit AS
        WITH classified AS (
            SELECT *, CASE
                WHEN split THEN 'dorado_split_requires_review'
                WHEN n=0 THEN 'no_exact_parent_qname'
                WHEN n<>1 THEN 'duplicate_calls_qname'
                WHEN pos=0 OR length(insert_seq)=0 THEN 'insert_not_exact'
                WHEN instr(substr(query,pos+1),insert_seq)>0 THEN 'ambiguous_insert_position'
                WHEN parent_records<>1 OR n_tagged<>1 THEN 'tagged_split_review'
                ELSE 'verified' END AS status
            FROM joined_calls
        )
        SELECT parent_uuid,bam_read,parent_records AS official_parent_records,
            n AS calls_parent_records,
            CASE WHEN status IN ('verified','tagged_split_review') THEN pos-1 END AS start0,
            CASE WHEN status IN ('verified','tagged_split_review') THEN pos-1+length(insert_seq) END AS end0,
            status FROM classified
    """)
    print(db.execute("SELECT status,count(*) FROM calls_audit GROUP BY status").fetchall(), flush=True)
    db.execute("""
        CREATE TABLE calls_inserts AS SELECT j.bam_read, substr(j.query,a.start0+1,a.end0-a.start0) AS sequence
        FROM joined_calls j JOIN calls_audit a USING(bam_read) WHERE a.status='verified'
    """)
    db.execute("""
        CREATE OR REPLACE VIEW training_reads AS
        SELECT r.* REPLACE (c.sequence AS sequence, false AS reverse)
        FROM reads r JOIN allowed_gene USING(gene) JOIN calls_inserts c USING(bam_read)
        WHERE r.parent_records=1
    """)
    usable = db.execute("SELECT count(*) FROM training_reads").fetchone()[0]
    if not usable:
        db.execute("ROLLBACK")
        raise RuntimeError("No verified inserts passed the original training filters")
    db.execute("DROP TABLE joined_calls")
    db.execute("DROP TABLE calls_stage")
    db.execute("COMMIT")
    print(f"Verified training reads: {usable}", flush=True)


def configure_db(db, output, limit):
    db.execute("SET memory_limit = ?", [limit])
    db.execute("SET temp_directory = ?", [str(output / "duckdb_spill")])
    db.execute("SET threads = 2")
    db.execute("SET preserve_insertion_order = false")


def main():
    p = argparse.ArgumentParser(description="Build a new PBC44593 spatial training database")
    p.add_argument("--root", type=Path, default=Path("visium_hd_2025.06"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--image", type=Path)
    p.add_argument("--scale", type=Path)
    p.add_argument("--targets", nargs="+", default=["Mbp", "Plp1", "Snap25"])
    p.add_argument("--patch-size", type=int, default=32)
    p.add_argument("--files-per-pass", type=int, default=8)
    p.add_argument("--resume-reconcile", action="store_true",
                   help="Reuse completed spatial matching in building.duckdb")
    p.add_argument("--memory-limit", default="4GB")
    args = p.parse_args()
    if args.patch_size < 2 or args.files_per_pass < 1 or len(set(args.targets)) != len(args.targets):
        p.error("Specify valid sizes and distinct target genes")
    root = args.root.resolve()
    output = args.out.resolve()
    calls = root / "flowcells/calls.sup.bam"
    tagged = root / "flowcells/bam/SAMPLE_S1_L001.tagged.bam"
    paths = sorted((root / "flowcells/PBC44593/pod5").rglob("*.pod5"))
    if not paths:
        p.error("No POD5 files in PBC44593/pod5")
    for path in (calls, tagged, root / "filtered_feature_bc_matrix.h5",
                 root / "tissue_positions.parquet", root / "barcode_mappings.parquet"):
        if not path.is_file():
            p.error(f"Missing input: {path}")
    subprocess.run(["samtools", "quickcheck", "-u", str(calls)], check=True)
    subprocess.run(["samtools", "quickcheck", str(tagged)], check=True)
    if (output / "dataset.duckdb").exists():
        p.error("A published dataset already exists")
    if args.resume_reconcile:
        if not (output / "building.duckdb").is_file():
            p.error("--resume-reconcile requires building.duckdb in --out")
    else:
        output.mkdir(parents=True)
        image = spatial_asset(root, output, "tissue_hires_image.png", args.image)
        scale = spatial_asset(root, output, "scalefactors_json.json", args.scale)
        factor = json.loads(scale.read_text())["tissue_hires_scalef"]
        config = dict(targets=args.targets, image=str(image), patch_size=args.patch_size)
        with duckdb.connect(str(output / "building.duckdb")) as db:
            configure_db(db, output, args.memory_limit)
            db.execute("CREATE TABLE settings(config VARCHAR)")
            build_labels(db, root / "filtered_feature_bc_matrix.h5",
                         root / "tissue_positions.parquet", args.targets, factor)
            db.execute("INSERT INTO settings VALUES (?)", [json.dumps(config)])
            db.execute(
                "CREATE TABLE files(path VARCHAR PRIMARY KEY, bytes BIGINT, mtime BIGINT, nreads BIGINT)"
            )
            db.execute(
                """CREATE TABLE reads(parent_uuid VARCHAR,pod5_file VARCHAR,bam_read VARCHAR PRIMARY KEY,
                          sequence VARCHAR,barcode_2um VARCHAR,gene VARCHAR,umi VARCHAR,chrom VARCHAR,
                          start0 BIGINT,cigar VARCHAR,reverse BOOLEAN,parent_records INTEGER,bin_id VARCHAR)"""
            )
            db.execute(
                """CREATE VIEW training_reads AS SELECT reads.* FROM reads JOIN allowed_gene
                          USING(gene) WHERE parent_records=1"""
            )
            db.execute(
                """CREATE VIEW samples AS SELECT labels.*,n_reads FROM labels JOIN
                          (SELECT bin_id,count(*) n_reads FROM training_reads GROUP BY bin_id) USING(bin_id)"""
            )
            for i in range(0, len(paths), args.files_per_pass):
                print(f"Scanning spatial annotations for POD5 batch starting at file {i+1}", flush=True)
                add_files(db, paths[i:i+args.files_per_pass], tagged,
                          root / "barcode_mappings.parquet", output)
    with duckdb.connect(str(output / "building.duckdb")) as db:
        configure_db(db, output, args.memory_limit)
        saved = sorted(db.execute("SELECT path,bytes,mtime FROM files").fetchall())
        if saved != sorted(tuple(stamp(path)) for path in paths):
            p.error("The POD5 inputs differ from the completed spatial build")
        reconcile(db, calls)
        db.execute("CHECKPOINT")
    result = output / "dataset.duckdb"
    (output / "building.duckdb").replace(result)
    print(result)


if __name__ == "__main__":
    main()
