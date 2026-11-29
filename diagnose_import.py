import time
import sys

def check_import(name, stmt):
    t0 = time.time()
    print(f"Importing {name}...", end=" ", flush=True)
    exec(stmt)
    print(f"Done in {time.time()-t0:.2f}s", flush=True)

check_import("dotenv", "from dotenv import load_dotenv; load_dotenv()")
import os
print("FORCE_SIMULATED_AI in env:", os.environ.get("FORCE_SIMULATED_AI"), flush=True)
check_import("cv2", "import cv2")
check_import("sqlite3", "import sqlite3")
check_import("flask", "from flask import Flask")
check_import("challan", "import challan")
check_import("vahan", "import vahan")
check_import("notifications", "import notifications")
check_import("violation_engine", "import violation_engine")
check_import("app", "import app")
print("All imports finished!", flush=True)
