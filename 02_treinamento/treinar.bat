@echo off
setlocal

REM Usa o inicializador py quando ele está disponível no Windows.
where py >nul 2>&1
if errorlevel 1 (
  python "%~dp0train.py"
) else (
  py -3 "%~dp0train.py"
)

REM Preserva o código de saída para indicar se o Python concluiu o treinamento.
set "TRAIN_EXIT_CODE=%ERRORLEVEL%"
echo.
if not "%TRAIN_EXIT_CODE%"=="0" (
  echo O treinamento nao foi concluido.
) else (
  echo resultados.json e modelo.pkl foram gerados nesta pasta.
)

REM Mantém a janela aberta para que as mensagens possam ser lidas.
pause
exit /b %TRAIN_EXIT_CODE%
