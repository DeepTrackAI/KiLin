; KíLín installer for 64-bit Windows. Build it with:
;   powershell -NoProfile -ExecutionPolicy Bypass -File setup\windows\build_installer.ps1 [-Wheel]
;
; The installer holds only uv, an icon and, with -Wheel, a wheel of this
; checkout. While installing, uv downloads Python 3.12 and installs KíLín
; (kilin[app]) into a versioned runtime under %LOCALAPPDATA%\kilin\runtime,
; choosing the PyTorch build for the computer's GPU. Models are downloaded
; later, inside the application. No administrator rights are needed.

#ifndef AppVersion
  #error Build with setup\windows\build_installer.ps1, which defines AppVersion.
#endif

[Setup]
; Keep this ID: Windows uses it to recognise updates of the same app.
AppId={{A4555CEA-915D-4237-998D-FDB55F170A4E}
; Serialize replacement of the per-user runtime across installer versions.
SetupMutex=KiLinSetup-A4555CEA-915D-4237-998D-FDB55F170A4E
AppName=KíLín
AppVersion={#AppVersion}
AppPublisher=KíLín developers
DefaultDirName={localappdata}\Programs\KiLin
DisableDirPage=yes
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir={#OutputDir}
OutputBaseFilename=KiLin-Setup-{#AppVersion}
SetupIconFile=kilin.ico
UninstallDisplayIcon={app}\kilin.ico
UninstallDisplayName=KíLín
; No licence page: as on macOS, KíLín shows its terms of use on first
; launch and records the acceptance (kilin/gui/terms.txt).
WizardStyle=modern
Compression=lzma2
SolidCompression=yes
; The repair-command variables below change the user environment.
ChangesEnvironment=yes
; RedirectionGuard, inherited by every program Setup starts, blocks the
; folder link uv makes for Python 3.12 (error 448, "untrusted mount
; point"). It guards elevated installers against link tricks in shared
; folders; this one runs as the user and writes only to the user's folders.
RedirectionGuard=no

[Tasks]
Name: "desktopicon"; Description: "Create a desktop shortcut"; Flags: unchecked

[Files]
Source: "{#StageDir}\uv.exe"; DestDir: "{app}"; Flags: ignoreversion
Source: "kilin.ico"; DestDir: "{app}"; Flags: ignoreversion
#ifdef WheelFile
Source: "{#StageDir}\{#WheelFile}"; DestDir: "{app}"; Flags: ignoreversion
#endif

[Icons]
Name: "{autoprograms}\KíLín"; Filename: "{code:RuntimeDir}\Scripts\kilin-gui.exe"; IconFilename: "{app}\kilin.ico"
Name: "{autodesktop}\KíLín"; Filename: "{code:RuntimeDir}\Scripts\kilin-gui.exe"; IconFilename: "{app}\kilin.ico"; Tasks: desktopicon

[Registry]
; The application offers backend-repair commands that must use this uv and
; this exact KíLín build, as the macOS launcher does.
Root: HKCU; Subkey: "Environment"; ValueType: string; ValueName: "KILIN_APP_UV"; ValueData: "{app}\uv.exe"; Flags: uninsdeletevalue
Root: HKCU; Subkey: "Environment"; ValueType: string; ValueName: "KILIN_APP_SPEC"; ValueData: "{code:Spec}"; Flags: uninsdeletevalue

[Run]
Filename: "{code:RuntimeDir}\Scripts\kilin-gui.exe"; Description: "Open KíLín"; Flags: postinstall nowait skipifsilent
Filename: "{localappdata}\kilin\runtime\install.log"; Description: "Show the install log (what was installed)"; Flags: postinstall shellexec nowait skipifsilent unchecked

[UninstallDelete]
; Only what the installer made; projects and preferences are kept.
Type: filesandordirs; Name: "{localappdata}\kilin\runtime"

[Code]
const
  { Where Windows keeps this app's uninstall entry, named after AppId. }
  UninstallKey = 'Software\Microsoft\Windows\CurrentVersion\Uninstall\{A4555CEA-915D-4237-998D-FDB55F170A4E}_is1';

var
  { Shows what uv downloads, the percentage and the time left. }
  ProgressPage: TOutputProgressWizardPage;
  { One bullet per download under the bar: downloaded or downloading. }
  DownloadList: TNewMemo;
  InstallLog, Activity: String;
  { Progress in tenths of a percent: this step's range and what is shown. }
  StepLow, StepHigh, Shown: Integer;
  { The downloads uv announced in this step, with sizes in KiB. }
  Names: array of String;
  Sizes: array of Int64;
  Done: array of Boolean;
  TotalKiB, DoneKiB: Int64;
  { Bytes received per network interface, to follow downloads that have
    not finished: uv only says when a file starts and when it ends. }
  NetPrevious, NetReceived: array of Int64;
  ReceivedKiB: Int64;
  Installing: Boolean;
  PageTick, DownloadTick, Timer: LongWord;
  { The runtime is not committed until Setup has installed its files. }
  RuntimePending, RuntimeHadBackup: Boolean;

function GetTickCount(): LongWord;
  external 'GetTickCount@kernel32.dll stdcall';
function SetTimer(Wnd, Id, Elapse, TimerFunc: LongWord): LongWord;
  external 'SetTimer@user32.dll stdcall';
function KillTimer(Wnd, Id: LongWord): BOOL;
  external 'KillTimer@user32.dll stdcall';
function GetIfTable(Table: AnsiString; var Size: LongWord; Order: BOOL): LongWord;
  external 'GetIfTable@iphlpapi.dll stdcall';

{ The number at the start of a version part, such as 2 for '2rc1'. }
function PartNumber(const Part: String): Integer;
var
  I: Integer;
begin
  Result := 0;
  I := 1;
  while (I <= Length(Part)) and (Part[I] >= '0') and (Part[I] <= '9') do
  begin
    Result := Result * 10 + Ord(Part[I]) - Ord('0');
    I := I + 1;
  end;
end;

{ Extract the suffix from a numeric patch component. }
function VersionSuffix(Part: String): String;
var
  I: Integer;
begin
  I := 1;
  while (I <= Length(Part)) and (Part[I] >= '0') and
      (Part[I] <= '9') do
    I := I + 1;
  Result := LowerCase(Copy(Part, I, Length(Part)));
end;

{ PEP 440 prerelease order: alpha < beta < release candidate < stable. }
function PhaseRank(Suffix: String): Integer;
begin
  if Suffix = '' then Result := 3
  else if Copy(Suffix, 1, 2) = 'rc' then Result := 2
  else if Copy(Suffix, 1, 1) = 'b' then Result := 1
  else if Copy(Suffix, 1, 1) = 'a' then Result := 0
  else Result := -1;
end;

function PhaseNumber(Suffix: String): Integer;
begin
  if Copy(Suffix, 1, 2) = 'rc' then Delete(Suffix, 1, 2)
  else if Suffix <> '' then Delete(Suffix, 1, 1);
  Result := PartNumber(Suffix);
end;

{ Compare major/minor/patch, then prerelease phase and its index.
  Negative means A is older, positive means A is newer. }
function CompareVersions(A, B: String): Integer;
var
  Cut, I: Integer;
  PartA, PartB, SuffixA, SuffixB: String;
begin
  Result := 0;
  for I := 1 to 3 do
  begin
    Cut := Pos('.', A);
    if Cut = 0 then Cut := Length(A) + 1;
    PartA := Copy(A, 1, Cut - 1);
    Delete(A, 1, Cut);
    Cut := Pos('.', B);
    if Cut = 0 then Cut := Length(B) + 1;
    PartB := Copy(B, 1, Cut - 1);
    Delete(B, 1, Cut);
    Result := PartNumber(PartA) - PartNumber(PartB);
    if Result <> 0 then Exit;
    if I = 3 then
    begin
      SuffixA := VersionSuffix(PartA);
      SuffixB := VersionSuffix(PartB);
      Result := PhaseRank(SuffixA) - PhaseRank(SuffixB);
      if Result = 0 then
        Result := PhaseNumber(SuffixA) - PhaseNumber(SuffixB);
    end;
  end;
end;

{ Offer to upgrade, reinstall or remove an earlier installation of KíLín,
  according to the installed version. }
function InitializeSetup(): Boolean;
var
  Version, Uninstaller, Install: String;
  Code, Order: Integer;
begin
  Result := True;
  if WizardSilent() or
      not RegQueryStringValue(HKCU, UninstallKey, 'UninstallString', Uninstaller) then
    Exit;
  if not RegQueryStringValue(HKCU, UninstallKey, 'DisplayVersion', Version) then
    Version := '';
  Order := CompareVersions('{#AppVersion}', Version);
  if Version = '{#AppVersion}' then
    Install := 'Reinstall KíLín ' + Version + #13#10 +
      'Install the same version again, for example to repair it.'
  else if Order > 0 then
    Install := 'Upgrade to KíLín {#AppVersion}' + #13#10 +
      'Replace version ' + Version + ' with the newer version.'
  else
    Install := 'Install the older KíLín {#AppVersion}' + #13#10 +
      'Replace the newer version ' + Version + '.';
  case TaskDialogMsgBox('KíLín ' + Version + ' is already installed.',
      'Projects and preferences are kept either way.', mbConfirmation,
      MB_YESNOCANCEL, [Install, 'Remove KíLín' + #13#10 +
        'Uninstall the program and its Python packages.'], 0) of
    IDYES:
      Result := True;
    IDNO:
      begin
        Exec(RemoveQuotes(Uninstaller), '', '', SW_SHOW,
          ewWaitUntilTerminated, Code);
        Result := False;
      end;
  else
    Result := False;
  end;
end;

procedure InitializeWizard();
begin
  ProgressPage := CreateOutputProgressPage('Installing Python and KíLín',
    'This takes several minutes and needs an internet connection.');
  DownloadList := TNewMemo.Create(ProgressPage);
  DownloadList.Parent := ProgressPage.Surface;
  DownloadList.ReadOnly := True;
  DownloadList.ScrollBars := ssVertical;
end;

function RuntimeRoot(): String;
begin
  Result := ExpandConstant('{localappdata}\kilin\runtime');
end;

{ One folder per version, so an update never runs half-installed code. }
function RuntimeDir(Param: String): String;
begin
  Result := RuntimeRoot() + '\{#AppVersion}';
end;

{ A Windows virtual environment contains absolute paths. Build at its
  final path and keep the old directory intact until Setup commits. }
function RuntimeBackup(const Runtime: String): String;
begin
  Result := Runtime + '.rollback';
end;

{ Never delete the only backup, even if removing a partial replacement
  or moving the backup back fails. A later Setup can retry the restore. }
function RestoreRuntime(const Runtime: String): Boolean;
var
  Backup: String;
begin
  Result := False;
  Backup := RuntimeBackup(Runtime);
  if not DirExists(Backup) then Exit;
  if DirExists(Runtime) then
    if not DelTree(Runtime, True, True, True) then Exit;
  Result := RenameFile(Backup, Runtime);
  if Result then
    Log('Restored previous runtime at ' + Runtime);
end;

{ Restore a previous runtime, or remove only an uncommitted fresh one.
  The flag prevents a second rollback from deleting the restored runtime. }
function RollbackRuntime(): Boolean;
var
  Runtime: String;
begin
  Result := True;
  if not RuntimePending then Exit;
  Runtime := RuntimeDir('');
  if RuntimeHadBackup then
    Result := RestoreRuntime(Runtime)
  else if DirExists(Runtime) then
    Result := DelTree(Runtime, True, True, True)
  else
    Result := not FileExists(Runtime);
  if Result then
    RuntimePending := False
  else
  begin
    Log('Runtime rollback incomplete. Close KíLín and run Setup again.');
    SaveStringToFile(InstallLog, 'Runtime rollback incomplete. Close KíLín ' +
      'and run Setup again.' + #13#10, True);
  end;
end;

{ Retire the backup by renaming it before recursive cleanup. If cleanup
  is interrupted, the retired directory must never be treated as a backup. }
procedure CommitRuntime();
var
  Runtime, Backup: String;
begin
  if not RuntimePending then Exit;
  RuntimePending := False;
  Runtime := RuntimeDir('');
  Backup := RuntimeBackup(Runtime);
  if DirExists(Backup) then
    if not RenameFile(Backup, Runtime + '.retired') then
      Log('Could not retire the previous runtime; kept intact at ' + Backup);
end;

{ What is installed, from PyPI or from the bundled wheel. }
function Spec(Param: String): String;
begin
#ifdef WheelFile
  Result := ExpandConstant('{app}\{#WheelFile}') + '[app]';
#else
  Result := 'kilin[app]=={#AppVersion}';
#endif
end;

{ A size as uv prints it, such as '2.3GiB' or '512.0KiB', in KiB. }
function SizeKiB(const S: String): Int64;
var
  Number, Scale: Int64;
  I: Integer;
  Decimal: Boolean;
  Suffix: String;
begin
  Number := 0;
  Scale := 1;
  Decimal := False;
  I := 1;
  while I <= Length(S) do
  begin
    if S[I] = '.' then
      Decimal := True
    else if (S[I] >= '0') and (S[I] <= '9') then
    begin
      Number := Number * 10 + Ord(S[I]) - Ord('0');
      if Decimal then
        Scale := Scale * 10;
    end
    else
      Break;
    I := I + 1;
  end;
  Suffix := Copy(S, I, Length(S));
  if Suffix = 'GiB' then
    Result := Number * 1048576 div Scale
  else if Suffix = 'MiB' then
    Result := Number * 1024 div Scale
  else if Suffix = 'KiB' then
    Result := Number div Scale
  else
    Result := Number div Scale div 1024;
end;

{ 1258291 KiB as '1.2 GiB'; less than a GiB in MiB. }
function ShowSize(KiB: Int64): String;
var
  Tenths: Int64;
begin
  if KiB >= 1048576 then
  begin
    Tenths := KiB * 10 div 1048576;
    Result := ' GiB';
  end
  else
  begin
    Tenths := KiB * 10 div 1024;
    Result := ' MiB';
  end;
  Result := IntToStr(Tenths div 10) + '.' + IntToStr(Tenths mod 10) + Result;
end;

function ShowMinutes(Seconds: Int64): String;
begin
  if Seconds < 60 then
    Result := 'less than a minute'
  else
    Result := IntToStr((Seconds + 30) div 60) + ' min';
end;

{ One line of the download list, such as
    • torch (2.3 GiB): downloaded }
function Bullet(I: Integer): String;
begin
  Result := '• ' + Names[I] + ' (' + ShowSize(Sizes[I]) + '): ';
  if Done[I] then
    Result := Result + 'downloaded'
  else
    Result := Result + 'downloading';
end;

{ The little-endian 32-bit number at a zero-based offset of a buffer. }
function ReadDWord(const Buffer: AnsiString; Offset: Integer): Int64;
begin
  Result := Ord(Buffer[Offset + 4]);
  Result := Result * 256 + Ord(Buffer[Offset + 3]);
  Result := Result * 256 + Ord(Buffer[Offset + 2]);
  Result := Result * 256 + Ord(Buffer[Offset + 1]);
end;

{ Add the bytes each network interface received since the last sample.
  The download uses one interface, and Windows lists some interfaces more
  than once, so the busiest interface counts, not the sum. Each MIB_IFROW
  is 860 bytes: its type is at 516 (24 is loopback) and the received
  bytes, a 32-bit counter that wraps, at 552. }
procedure SampleNetwork();
var
  Buffer: AnsiString;
  Size: LongWord;
  Count, I, Row: Integer;
  Octets, Delta: Int64;
begin
  Size := 0;
  GetIfTable('', Size, True);
  if Size = 0 then
    Exit;
  SetLength(Buffer, Size);
  if GetIfTable(Buffer, Size, True) <> 0 then
    Exit;
  Count := ReadDWord(Buffer, 0);
  if 4 + Count * 860 > Length(Buffer) then
    Exit;
  if Count <> GetArrayLength(NetPrevious) then
  begin
    SetArrayLength(NetPrevious, Count);
    SetArrayLength(NetReceived, Count);
    for I := 0 to Count - 1 do
    begin
      NetPrevious[I] := -1;
      NetReceived[I] := 0;
    end;
  end;
  for I := 0 to Count - 1 do
  begin
    Row := 4 + I * 860;
    if ReadDWord(Buffer, Row + 516) = 24 then
      Continue;
    Octets := ReadDWord(Buffer, Row + 552);
    if NetPrevious[I] >= 0 then
    begin
      Delta := Octets - NetPrevious[I];
      if Delta < 0 then
        Delta := Delta + 4294967296;
      NetReceived[I] := NetReceived[I] + Delta;
    end;
    NetPrevious[I] := Octets;
    if NetReceived[I] div 1024 > ReceivedKiB then
      ReceivedKiB := NetReceived[I] div 1024;
  end;
end;

{ What has been downloaded: at least the finished files, and the bytes
  received while files are still coming, short of the whole total. }
function DownloadedKiB(): Int64;
begin
  Result := ReceivedKiB;
  if Result > TotalKiB * 99 div 100 then
    Result := TotalKiB * 99 div 100;
  if Result < DoneKiB then
    Result := DoneKiB;
end;

{ Show the percentage, the downloaded size and an estimate of the time
  left. Downloads fill 95% of the step; installing them the rest. }
procedure UpdateProgress();
var
  Position: Integer;
  Elapsed, Downloaded: Int64;
  Heading, Details: String;
begin
  Downloaded := DownloadedKiB();
  Position := StepLow;
  if Installing then
    Position := StepLow + (StepHigh - StepLow) * 19 div 20
  else if TotalKiB > 0 then
    Position := StepLow + (StepHigh - StepLow) * 19 * Downloaded div TotalKiB div 20;
  { New downloads add to the total; the bar never moves back. }
  if Position > Shown then
    Shown := Position;
  ProgressPage.SetProgress(Shown, 1000);
  Details := IntToStr(Shown div 10) + '%';
  Heading := Activity;
  { uv names only large downloads, so the list is not every package. }
  if not Installing and (StepLow > 0) and (GetArrayLength(Names) > 0) then
    Heading := 'Downloading packages';
  if (TotalKiB > 0) and not Installing then
  begin
    Details := Details + ', ' + ShowSize(Downloaded) + ' of ' +
      ShowSize(TotalKiB) + ' downloaded';
    Elapsed := GetTickCount() - DownloadTick;
    { Estimate from the download speed once it has settled. }
    if (Downloaded * 50 >= TotalKiB) and (Elapsed >= 10000) then
      Details := Details + ', about ' + ShowMinutes(Elapsed *
        (TotalKiB - Downloaded) div Downloaded div 1000) + ' left';
  end
  else
    Details := Details + ', ' + ShowMinutes((GetTickCount() - PageTick) div 1000)
      + ' so far';
  ProgressPage.SetText(Heading, Details);
end;

{ Refresh the time every second, also while uv prints nothing. }
procedure OnTimer(Arg1, Arg2, Arg3, Arg4: LongWord);
begin
  SampleNetwork();
  UpdateProgress();
end;

{ The position of the last ' (' in S, or 0. }
function LastParen(const S: String): Integer;
begin
  Result := Length(S) - 1;
  while (Result > 0) and (Copy(S, Result, 2) <> ' (') do
    Result := Result - 1;
end;

{ Each line uv prints: follow the downloads and keep it in the log. uv
  prints 'Downloading torch (2.3GiB)' when a large download starts,
  'Downloaded torch' when it ends and 'Prepared 152 packages' before
  installing them; other lines are shown as they are. The log keeps what
  was downloaded, as 'Downloaded torch (2.3 GiB)', not what started. }
procedure ShowUvLine(const S: String; const Error, FirstLine: Boolean);
var
  Line, Name, Logged: String;
  I, Cut: Integer;
begin
  Line := Trim(S);
  Logged := S;
  Cut := LastParen(Line);
  if (Pos('Downloading ', Line) = 1) and (Cut > 12) then
  begin
    I := GetArrayLength(Names);
    SetArrayLength(Names, I + 1);
    SetArrayLength(Sizes, I + 1);
    SetArrayLength(Done, I + 1);
    Names[I] := Copy(Line, 13, Cut - 13);
    Sizes[I] := SizeKiB(Copy(Line, Cut + 2, Length(Line) - Cut - 2));
    Done[I] := False;
    TotalKiB := TotalKiB + Sizes[I];
    Logged := '';
    if I = 0 then
      DownloadTick := GetTickCount();
    { The newest download goes on top. }
    DownloadList.Lines.Insert(0, Bullet(I));
  end
  else if Pos('Downloaded ', Line) = 1 then
  begin
    Name := Copy(Line, 12, Length(Line));
    for I := 0 to GetArrayLength(Names) - 1 do
      if not Done[I] and (Pos(Name, Names[I]) = 1) then
      begin
        Done[I] := True;
        DoneKiB := DoneKiB + Sizes[I];
        { Only this line changes, so the list keeps its scroll position. }
        DownloadList.Lines[GetArrayLength(Names) - 1 - I] := Bullet(I);
        Logged := 'Downloaded ' + Names[I] + ' (' + ShowSize(Sizes[I]) + ')';
        Break;
      end;
  end
  else if Pos('Prepared ', Line) = 1 then
  begin
    Installing := True;
    Activity := 'Installing the downloaded packages';
  end
  else if Line <> '' then
    Activity := Line;
  if Logged <> '' then
    SaveStringToFile(InstallLog, Logged + #13#10, True);
  UpdateProgress();
end;

{ Run uv hidden for one step, filling the bar from Low to High tenths of a
  percent; True when it succeeds. }
function RunUv(const Uv, Arguments, Title: String; Low, High: Integer): Boolean;
var
  Code: Integer;
  Command: String;
begin
  Activity := Title;
  StepLow := Low;
  StepHigh := High;
  SetArrayLength(Names, 0);
  SetArrayLength(Sizes, 0);
  SetArrayLength(Done, 0);
  TotalKiB := 0;
  DoneKiB := 0;
  Installing := False;
  DownloadList.Lines.Clear();
  SetArrayLength(NetPrevious, 0);
  SetArrayLength(NetReceived, 0);
  ReceivedKiB := 0;
  SampleNetwork();
  UpdateProgress();
  Command := 'set "UV_PYTHON_INSTALL_DIR=' + RuntimeRoot() + '\python"' +
    ' && set "UV_CACHE_DIR=' + RuntimeRoot() + '\uv-cache"' +
    ' && "' + Uv + '" ' + Arguments;
  Result := ExecAndLogOutput(ExpandConstant('{cmd}'), '/C "' + Command + '"',
    '', SW_HIDE, ewWaitUntilTerminated, Code, @ShowUvLine) and (Code = 0);
  if Result then
    Shown := High;
end;

{ Install Python and KíLín before any file is copied. A failed repair
  restores the previous runtime at its original path. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Uv, Runtime, Backup, Source: String;
  Installed: Boolean;
begin
  Result := '';
  ExtractTemporaryFile('uv.exe');
  Uv := ExpandConstant('{tmp}\uv.exe');
#ifdef WheelFile
  ExtractTemporaryFile('{#WheelFile}');
  Source := ExpandConstant('{tmp}\{#WheelFile}') + '[app]';
#else
  Source := Spec('');
#endif
  Runtime := RuntimeDir('');
  Backup := RuntimeBackup(Runtime);
  InstallLog := RuntimeRoot() + '\install.log';
  if not ForceDirectories(RuntimeRoot()) then
  begin
    Result := 'Could not create the KíLín runtime directory.';
    Exit;
  end;
  { A terminated Setup may have left its backup and a partial replacement.
    Restore it before starting another repair; never overwrite the backup. }
  if not RollbackRuntime() then
  begin
    Result := 'Could not finish the previous runtime rollback. Close KíLín ' +
      'and run Setup again. Details: ' + InstallLog;
    Exit;
  end;
  if DirExists(Backup) then
    if not RestoreRuntime(Runtime) then
    begin
      Result := 'Could not restore the previous runtime from ' + Backup +
        '. Close KíLín and run Setup again.';
      Exit;
    end;
  if FileExists(Runtime) or FileExists(Backup) then
  begin
    Result := 'A file is blocking the KíLín runtime or its backup directory.';
    Exit;
  end;
  RuntimeHadBackup := DirExists(Runtime);
  if RuntimeHadBackup then
  begin
    if not RenameFile(Runtime, Backup) then
    begin
      Result := 'Could not preserve the previous runtime. Close KíLín ' +
        'and run Setup again.';
      Exit;
    end;
  end;
  RuntimePending := True;
  if RuntimeHadBackup then
    Log('Preserved previous runtime at ' + Backup);
  { No line may start with '#': the preprocessor reads it as a directive. }
  Installed := False;
  try
    SaveStringToFile(InstallLog, 'KíLín {#AppVersion} from ' + Source + #13#10 +
      'Into ' + Runtime + #13#10 + 'Lines starting with + are the ' +
      'installed packages and their versions.' + #13#10#13#10, False);
    Shown := 0;
    PageTick := GetTickCount();
    ProgressPage.Show();
    { Fit the list under the bar now that the wizard has its final size. }
    DownloadList.Top := ProgressPage.ProgressBar.Top +
      ProgressPage.ProgressBar.Height + ScaleY(12);
    DownloadList.Width := ProgressPage.SurfaceWidth;
    DownloadList.Height := ProgressPage.SurfaceHeight - DownloadList.Top;
    Timer := SetTimer(0, 0, 1000, CreateCallback(@OnTimer));
    try
      { --torch-backend auto picks the CUDA build of PyTorch for an NVIDIA
        GPU and the CPU build otherwise; PyPI alone has only the CPU build. }
      Installed :=
        RunUv(Uv, 'venv --python 3.12 "' + Runtime + '"',
          'Getting Python 3.12', 0, 50) and
        RunUv(Uv, 'pip install --torch-backend auto --python "' + Runtime +
            '\Scripts\python.exe" "' + Source + '"',
          'Finding the packages KíLín needs', 50, 1000) and
        FileExists(Runtime + '\Scripts\kilin-gui.exe');
    finally
      KillTimer(0, Timer);
      ProgressPage.Hide();
    end;
  except
    Installed := False;
    Log('Runtime preparation failed: ' + GetExceptionMessage);
  end;
  if not Installed then
  begin
    Result := 'KíLín could not be installed. Check the internet ' +
      'connection and run the installer again. Details: ' + InstallLog;
    if not RollbackRuntime() then
    begin
      Result := Result + #13#10 + 'Runtime rollback is incomplete. Close ' +
        'KíLín and run Setup again.';
      if RuntimeHadBackup then
        Result := Result + ' Do not delete the backup at ' + Backup;
    end;
  end;
  DelTree(RuntimeRoot() + '\uv-cache', True, True, True);
end;

{ Setup can still fail or be cancelled after preparation but before commit. }
procedure DeinitializeSetup();
begin
  if RuntimePending then
    RollbackRuntime();
end;

{ After a successful update, retire the backup and remove old runtimes.
  Keep intact rollback directories if they could not be retired. A runtime
  still in use stays and is removed by a later update. }
procedure CurStepChanged(CurStep: TSetupStep);
var
  Found: TFindRec;
begin
  if CurStep <> ssPostInstall then
    Exit;
  CommitRuntime();
  if FindFirst(RuntimeRoot() + '\*', Found) then
  try
    repeat
      if (Found.Attributes and FILE_ATTRIBUTE_DIRECTORY <> 0)
          and (Found.Name <> '.') and (Found.Name <> '..')
          and (Found.Name <> 'python') and (Found.Name <> '{#AppVersion}')
          and (LowerCase(ExtractFileExt(Found.Name)) <> '.rollback') then
        DelTree(RuntimeRoot() + '\' + Found.Name, True, True, True);
    until not FindNext(Found);
  finally
    FindClose(Found);
  end;
end;
