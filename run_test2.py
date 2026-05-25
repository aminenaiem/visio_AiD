import sys
import traceback

sys.argv = ['main.py']
try:
    import main
    main.main()
except Exception:
    with open("err4.txt", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
