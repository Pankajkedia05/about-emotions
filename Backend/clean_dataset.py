import os
from PIL import Image

DATA_DIRS = ["train", "validation"]

for base in DATA_DIRS:
    if not os.path.exists(base):
        print(f"⚠ Folder not found: {base}")
        continue

    for emotion in os.listdir(base):
        folder = os.path.join(base, emotion)

        if not os.path.isdir(folder):
            continue

        for file in os.listdir(folder):
            path = os.path.join(folder, file)

            try:
                with Image.open(path) as img:
                    img.verify()   # check image validity

            except Exception as e:
                print(f"❌ Corrupt/Locked image skipped: {path}")
                print(f"   Reason: {e}")
                # ❗ DO NOT DELETE (Windows file lock issue)
                continue

print("✅ Dataset check completed successfully")
