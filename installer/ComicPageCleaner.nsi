; Comic Page Cleaner: the Windows setup program (NSIS, https://nsis.sourceforge.io).
; Built by the Release workflow (.github/workflows/release.yml):
;   makensis -DVERSION=0.36.68 -DEXE=..\dist\ComicPageCleaner-v0.36.68.exe -DOUT=..\dist\ComicPageCleaner-Setup.exe ComicPageCleaner.nsi
; Installs for the current user only (no administrator needed). Your settings in %APPDATA%\ComicPageCleaner
; are never touched, by installing, updating or uninstalling.

Unicode true
!include "MUI2.nsh"

!ifndef VERSION
  !error "Give the version: makensis -DVERSION=x.y.z"
!endif
!ifndef EXE
  !error "Give the built program: makensis -DEXE=path\ComicPageCleaner-vX.exe"
!endif
!ifndef OUT
  !define OUT "ComicPageCleaner-Setup.exe"
!endif

!define APP "Comic Page Cleaner"
!define UNINST_KEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\ComicPageCleaner"
!define APP_KEY "Software\ComicPageCleaner"

Name "${APP} ${VERSION}"
OutFile "${OUT}"
RequestExecutionLevel user
InstallDir "$LOCALAPPDATA\Programs\${APP}"
InstallDirRegKey HKCU "${APP_KEY}" "InstallDir"
SetCompressor /SOLID lzma
BrandingText "${APP} ${VERSION}"

VIProductVersion "${VERSION}.0"
VIAddVersionKey "ProductName" "${APP}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "${APP} setup"
VIAddVersionKey "LegalCopyright" "${APP}"

!define MUI_ABORTWARNING
!define MUI_WELCOMEPAGE_TEXT "This installs ${APP} ${VERSION}.$\r$\n$\r$\nIf it is already installed, this updates it. Your settings are kept.$\r$\n$\r$\nIf ${APP} is open, close it first."
!insertmacro MUI_PAGE_WELCOME
!insertmacro MUI_PAGE_DIRECTORY
!insertmacro MUI_PAGE_COMPONENTS
!insertmacro MUI_PAGE_INSTFILES
!define MUI_FINISHPAGE_RUN "$INSTDIR\ComicPageCleaner.exe"
!define MUI_FINISHPAGE_RUN_TEXT "Start ${APP} now"
!insertmacro MUI_PAGE_FINISH
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Section "${APP} (required)" SecApp
  SectionIn RO
  SetOutPath "$INSTDIR"
  ; One fixed name, so the shortcuts keep working after every update
  File "/oname=ComicPageCleaner.exe" "${EXE}"
  WriteUninstaller "$INSTDIR\Uninstall Comic Page Cleaner.exe"
  CreateShortcut "$SMPROGRAMS\${APP}.lnk" "$INSTDIR\ComicPageCleaner.exe" "" "$INSTDIR\ComicPageCleaner.exe" 0 SW_SHOWNORMAL "" "Clean scanned comic pages"

  WriteRegStr HKCU "${APP_KEY}" "InstallDir" "$INSTDIR"
  WriteRegStr HKCU "${APP_KEY}" "Version" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayName" "${APP}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${UNINST_KEY}" "Publisher" "${APP}"
  WriteRegStr HKCU "${UNINST_KEY}" "DisplayIcon" "$INSTDIR\ComicPageCleaner.exe"
  WriteRegStr HKCU "${UNINST_KEY}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${UNINST_KEY}" "UninstallString" '"$INSTDIR\Uninstall Comic Page Cleaner.exe"'
  WriteRegStr HKCU "${UNINST_KEY}" "QuietUninstallString" '"$INSTDIR\Uninstall Comic Page Cleaner.exe" /S'
  WriteRegStr HKCU "${UNINST_KEY}" "URLInfoAbout" "https://github.com/Hirkos97/Comicbook-Cleaner"
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoModify" 1
  WriteRegDWORD HKCU "${UNINST_KEY}" "NoRepair" 1
SectionEnd

Section "Desktop shortcut" SecDesktop
  CreateShortcut "$DESKTOP\${APP}.lnk" "$INSTDIR\ComicPageCleaner.exe" "" "$INSTDIR\ComicPageCleaner.exe" 0 SW_SHOWNORMAL "" "Clean scanned comic pages"
SectionEnd

!insertmacro MUI_FUNCTION_DESCRIPTION_BEGIN
  !insertmacro MUI_DESCRIPTION_TEXT ${SecApp} "The program, a Start menu shortcut and an entry in Installed apps for uninstalling."
  !insertmacro MUI_DESCRIPTION_TEXT ${SecDesktop} "A ${APP} shortcut on your desktop."
!insertmacro MUI_FUNCTION_DESCRIPTION_END

Section "Uninstall"
  Delete "$INSTDIR\ComicPageCleaner.exe"
  Delete "$SMPROGRAMS\${APP}.lnk"
  Delete "$DESKTOP\${APP}.lnk"
  Delete "$INSTDIR\Uninstall Comic Page Cleaner.exe"
  RMDir "$INSTDIR"
  DeleteRegKey HKCU "${UNINST_KEY}"
  DeleteRegKey HKCU "${APP_KEY}"
SectionEnd
