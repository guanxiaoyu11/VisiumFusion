import os
import duckdb, glob, csv

con = duckdb.connect(os.environ["VISIUM_DB"], read_only=True)
con.execute("set threads=2")
con.execute("set memory_limit='1GB'")
ids = [
    r["id"] for r in csv.DictReader(open("../data/train_lowmem_20261203_162039.csv"))
]
rows = con.execute(
    "select bin_id,gene from training_reads where bin_id in (select unnest(?)) qualify row_number() over(partition by bin_id order by parent_uuid,bam_read)<=2",
    [ids],
).fetchall()
print(len(rows), rows[:4])
with open("input_genes.csv", "w") as f:
    csv.writer(f).writerows(rows)
