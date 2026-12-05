@echo off
rem Builds XUMA's dxil-spirv (DXIL_SPIRV_DIR: upstream at BASE + xuma.patch) and dxil-probe, and installs both.
if "%DXIL_SPIRV_DIR%"=="" (echo set DXIL_SPIRV_DIR & exit /b 1)
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set D=%DXIL_SPIRV_DIR%
set OUT=%USERPROFILE%\.local\share\boxon\vkback
cmake -S %D% -B %D%\build -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 1
cmake --build %D%\build --parallel || exit /b 1
mkdir %OUT% 2>nul
cl /nologo /O2 /std:c++17 /EHsc %~dp0..\..\greenfield\vkback\tools\probe.cpp /I%D% /Fe:%OUT%\dxil-probe.exe /Fo:%D%\build\ /link /LIBPATH:%D%\build dxil-spirv-c-shared.lib || exit /b 1
copy /y %D%\build\dxil-spirv-c-shared.dll %OUT%\ >nul
echo BUILT
