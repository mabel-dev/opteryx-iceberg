"""Prints the Spark SQL that writes the lk.spark tables, each followed by its rows as Spark reads them."""

D = "(id BIGINT, grp INT, name STRING, v DOUBLE, d DATE, amt DECIMAL(10,2)) USING iceberg"
R = "SELECT /*+ COALESCE(1) */ id, CAST(id%5 AS INT), CASE WHEN id%11=0 THEN NULL ELSE concat('n',id) END, id*0.5D, date_add(DATE'2026-01-01', CAST(id%90 AS INT)), CAST(id*0.25 AS DECIMAL(10,2)) FROM range({a},{b})"
MOR = "'write.delete.mode'='merge-on-read','write.update.mode'='merge-on-read','write.merge.mode'='merge-on-read'"
out = ["CREATE NAMESPACE IF NOT EXISTS lk.spark;"]


def T(name, v, steps, part="", props="", mode=MOR):
    t = f"lk.spark.{name}"
    out.append(f"CREATE TABLE {t} {D} {part} TBLPROPERTIES ('format-version'='{v}',{mode}{props});")
    for a, b in ((0, 1000), (1000, 2500), (2500, 4000)):
        out.append(f"INSERT INTO {t} {R.format(a=a, b=b)};")
    for s in steps:
        out.append(s.replace("{t}", t) + ";")
    out.append(
        f"INSERT OVERWRITE DIRECTORY 'file:///work/rows_spark/spark.{name}' USING json OPTIONS('ignoreNullFields'='false') SELECT /*+ COALESCE(1) */ * FROM {t};"
    )


d1, d2 = "DELETE FROM {t} WHERE id%7=0", "DELETE FROM {t} WHERE id%5=1 AND id>1500"
upd = "UPDATE {t} SET name='u', v=v+1 WHERE id%13=0"
mrg = "MERGE INTO {t} t USING (SELECT id*3 AS id FROM range(0,2000)) s ON t.id=s.id WHEN MATCHED AND s.id%2=0 THEN DELETE WHEN MATCHED THEN UPDATE SET name='m' WHEN NOT MATCHED THEN INSERT (id,grp,name,v,d,amt) VALUES (s.id,9,'new',0D,DATE'2026-06-01',1.00)"
for v in (2, 3):
    T(f"v{v}_flat", v, [d1, d2])
    T(f"v{v}_part", v, [d1, upd], "PARTITIONED BY (grp)")
    T(
        f"v{v}_bucket_file",
        v,
        [d1, d2],
        "PARTITIONED BY (bucket(4,name))",
        ",'write.delete.granularity'='file'",
    )
    T(f"v{v}_merge", v, [mrg])
    T(
        f"v{v}_rewritten",
        v,
        [
            d1,
            "CALL lk.system.rewrite_data_files(table=>'lk.{t}', options=>map('rewrite-all','true'))".replace(
                "{t}", f"spark.v{v}_rewritten"
            ),
        ],
    )
    T(
        f"v{v}_evolved",
        v,
        [
            d1,
            "ALTER TABLE {t} ADD PARTITION FIELD grp",
            "INSERT INTO {t} " + R.format(a=4000, b=5000),
            d2,
        ],
    )
T("v3_upgraded", 2, [d1, "ALTER TABLE {t} SET TBLPROPERTIES('format-version'='3')", d2])
T(
    "v2_cow",
    2,
    [d1, upd],
    mode="'write.delete.mode'='copy-on-write','write.update.mode'='copy-on-write'",
)
print("\n".join(out))
