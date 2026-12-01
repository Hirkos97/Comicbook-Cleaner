"""Writes version_info.txt for PyInstaller so the exe shows its version in Properties > Details."""
import comic_cleaner as cc
v = tuple((list(map(int, cc.__version__.split("."))) + [0, 0, 0, 0])[:4])
open("version_info.txt", "w", encoding="utf-8").write(f"""VSVersionInfo(
  ffi=FixedFileInfo(filevers={v}, prodvers={v}, mask=0x3f, flags=0x0, OS=0x40004, fileType=0x1, subtype=0x0, date=(0, 0)),
  kids=[
    StringFileInfo([StringTable('040904B0', [
      StringStruct('CompanyName', ''),
      StringStruct('FileDescription', 'Comic Page Cleaner'),
      StringStruct('FileVersion', '{cc.__version__}'),
      StringStruct('InternalName', 'ComicPageCleaner'),
      StringStruct('OriginalFilename', 'ComicPageCleaner-v{cc.__version__}.exe'),
      StringStruct('ProductName', 'Comic Page Cleaner'),
      StringStruct('ProductVersion', '{cc.__version__}')])]),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
""")
print(cc.__version__)
