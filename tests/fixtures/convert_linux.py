import os
from pathlib import Path
os.chdir("./assignment1-basics/tests/fixtures")


txt_files = list(Path('.').glob('*.txt'))

for file in txt_files:
    with open(file, 'r', encoding='utf-8') as f:
        text = f.read()

    with open(file, 'w', encoding="utf-8", newline='') as f:
        f.write(text)
    
    print(f"已转换文件: {file}")