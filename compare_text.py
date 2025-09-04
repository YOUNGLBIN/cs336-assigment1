def read_file(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

text = read_file("text_full.txt")
chunk = read_file("chunk_full.txt")

if text == chunk:
    print("✅ 两个文件内容完全一致")
else:
    print("❌ 内容不一致")

    # 可选：定位第一个不同的位置
    min_len = min(len(text), len(chunk))
    for i in range(min_len):
        if text[i] != chunk[i]:
            print(f"⚠️ 从位置 {i} 开始不同")
            print(f"text  中字符: {repr(text[i:i+20])}")
            print(f"chunk 中字符: {repr(chunk[i:i+20])}")
            break

    if len(text) != len(chunk):
        print(f"📏 文件长度不同：text = {len(text)}, chunk = {len(chunk)}")