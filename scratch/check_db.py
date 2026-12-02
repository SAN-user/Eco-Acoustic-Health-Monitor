import sqlite3
import json

conn = sqlite3.connect('data/eco_acoustic.db')
cursor = conn.cursor()
cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
tables = cursor.fetchall()
print('Tables:', tables)

for t in tables:
    t_name = t[0]
    cursor.execute(f'SELECT count(*) FROM {t_name}')
    count = cursor.fetchone()[0]
    print(f'\nTable {t_name}: {count} rows')
    cursor.execute(f'SELECT * FROM {t_name} ORDER BY id DESC LIMIT 5')
    rows = cursor.fetchall()
    col_names = [d[0] for d in cursor.description]
    print('  Columns:', col_names)
    for r in rows:
        print('   ', dict(zip(col_names, r)))
