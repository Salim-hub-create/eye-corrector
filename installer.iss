[Setup]
AppName=EyeContactFix
AppVersion=1.0.0
DefaultDirName={autopf}\EyeContactFix
DefaultGroupName=EyeContactFix
OutputDir=Output
OutputBaseFilename=Setup_EyeContactFix
Compression=lzma
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "dist\EyeContactFix\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\EyeContactFix"; Filename: "{app}\EyeContactFix.exe"
Name: "{autodesktop}\EyeContactFix"; Filename: "{app}\EyeContactFix.exe"

[Run]
Filename: "{app}\EyeContactFix.exe"; Description: "Launch EyeContactFix"; Flags: nowait postinstall skipifsilent
