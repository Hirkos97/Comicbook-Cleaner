"""Installs, updates and uninstalls dist/ComicPageCleaner-Setup.exe silently, and checks each step.

Windows only (the Release workflow runs it after building the setup program):  py installer/test_setup.py VERSION
It uses a test folder and removes everything it installed when it finishes."""
import os
import subprocess
import sys
import tempfile
import winreg

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SETUP = os.path.join(ROOT, "dist", "ComicPageCleaner-Setup.exe")
DIR = os.path.join(tempfile.gettempdir(), "Comic Page Cleaner test install")
EXE = os.path.join(DIR, "ComicPageCleaner.exe")
UNINST = os.path.join(DIR, "Uninstall Comic Page Cleaner.exe")
START_MENU = os.path.join(os.environ["APPDATA"], r"Microsoft\Windows\Start Menu\Programs\Comic Page Cleaner.lnk")
DESKTOP_LNK = os.path.join(os.path.expanduser("~"), "Desktop", "Comic Page Cleaner.lnk")
KEY = r"Software\Microsoft\Windows\CurrentVersion\Uninstall\ComicPageCleaner"


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what)
    if not ok:
        raise SystemExit("Setup test failed: " + what)


def reg(name):
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, KEY) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def install():
    subprocess.run('"%s" /S /D=%s' % (SETUP, DIR), check=True)  # /D last, without quotes


def main():
    version = sys.argv[1]
    print("1. First install")
    install()
    check(os.path.getsize(EXE) > 1000000, "program installed as ComicPageCleaner.exe")
    check(os.path.exists(UNINST), "uninstaller is there")
    check(os.path.exists(START_MENU), "Start menu shortcut")
    check(os.path.exists(DESKTOP_LNK), "desktop shortcut")
    check(reg("DisplayVersion") == version, "listed in Installed apps as version " + version)
    print("2. Installing again (an update) replaces the program")
    os.remove(EXE)
    install()
    check(os.path.exists(EXE), "program put back")
    print("3. Uninstall")
    subprocess.run('"%s" /S _?=%s' % (UNINST, DIR), check=True)  # _?= waits for it to finish
    check(not os.path.exists(EXE), "program removed")
    check(not os.path.exists(START_MENU), "Start menu shortcut removed")
    check(not os.path.exists(DESKTOP_LNK), "desktop shortcut removed")
    check(reg("DisplayName") is None, "removed from Installed apps")
    os.remove(UNINST)  # left behind by _?= (normal uninstalls remove it)
    os.rmdir(DIR)
    print("Setup test passed for version", version)


if __name__ == "__main__":
    main()
