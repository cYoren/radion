Unicode True
!include "MUI2.nsh"
!include "x64.nsh"

Name "Radion"
OutFile "${OUTPUT}"
InstallDir "$LOCALAPPDATA\Programs\Radion"
RequestExecutionLevel user
SetCompressor /SOLID zlib
SetDatablockOptimize off
Icon "assets\radion.ico"
VIProductVersion "${VERSION}.0"
VIAddVersionKey /LANG=1033 "ProductName" "Radion"
VIAddVersionKey /LANG=1033 "FileDescription" "Radion Windows x64 Setup"
VIAddVersionKey /LANG=1033 "FileVersion" "${VERSION}"
VIAddVersionKey /LANG=1033 "LegalCopyright" "Radion contributors"

!define ARP "Software\Microsoft\Windows\CurrentVersion\Uninstall\Radion"
!insertmacro MUI_PAGE_INSTFILES
!insertmacro MUI_UNPAGE_CONFIRM
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

Function .onInit
  ${IfNot} ${IsNativeAMD64}
    MessageBox MB_ICONSTOP "This installer requires Windows x64."
    Abort
  ${EndIf}
  StrCpy $INSTDIR "$LOCALAPPDATA\Programs\Radion"
FunctionEnd

Function un.onInit
  StrCmp $INSTDIR "$LOCALAPPDATA\Programs\Radion" +2
  Abort
FunctionEnd

!macro StopRuntime
  IfFileExists "$INSTDIR\resources\runtime\python\python.exe" 0 stopped
  nsExec::ExecToStack '"$INSTDIR\resources\runtime\python\python.exe" -I -m radion.desktop --stop'
  Pop $0
  Pop $1
  StrCmp $0 "0" stopped
  MessageBox MB_ICONSTOP "Radion did not stop. Quit Radion before running Setup again." /SD IDOK
  SetErrorLevel 1
  Abort
  stopped:
!macroend

Section "Radion"
  SetShellVarContext current
  SetRegView 64
  !insertmacro StopRuntime
  SetOutPath "$INSTDIR"
  File /r "${PAYLOAD}/*"
  WriteUninstaller "$INSTDIR\Uninstall.exe"
  CreateDirectory "$SMPROGRAMS\Radion"
  CreateShortcut "$SMPROGRAMS\Radion\Radion.lnk" "$INSTDIR\Radion.exe" "" "$INSTDIR\resources\app\assets\radion.ico"
  WriteRegStr HKCU "${ARP}" "DisplayName" "Radion"
  WriteRegStr HKCU "${ARP}" "DisplayVersion" "${VERSION}"
  WriteRegStr HKCU "${ARP}" "InstallLocation" "$INSTDIR"
  WriteRegStr HKCU "${ARP}" "UninstallString" '$\"$INSTDIR\Uninstall.exe$\"'
  WriteRegDWORD HKCU "${ARP}" "NoModify" 1
  WriteRegDWORD HKCU "${ARP}" "NoRepair" 1
SectionEnd

Section "Uninstall"
  SetShellVarContext current
  SetRegView 64
  !insertmacro StopRuntime
  ; Only this per-user program directory is removed, never LocalAppData\radion.
  SetOutPath "$LOCALAPPDATA"
  ClearErrors
  RMDir /r "$INSTDIR"
  IfErrors 0 +3
    SetErrorLevel 1
    Abort
  Delete "$SMPROGRAMS\Radion\Radion.lnk"
  RMDir "$SMPROGRAMS\Radion"
  DeleteRegKey HKCU "${ARP}"
SectionEnd
