import traceback
import sys

try:
    with open("main.py") as f:
        code = compile(f.read(), "main.py", "exec")
        exec(code, {})
except Exception as e:
    with open("err3.txt", "w", encoding="utf-8") as f:
        f.write(traceback.format_exc())
