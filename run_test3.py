import traceback
import sys

try:
    import main
    app = main.VisionAssistant(config=main.load_config(), no_gui=True)
    print("SUCCESS")
except Exception:
    with open("err5.txt", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
    print("FAILED")
