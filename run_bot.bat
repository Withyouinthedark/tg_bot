@echo off
REM 
REM  
REM  
REM 
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\activate.bat" (
    echo [ОШИБКА] Не найдено окружение .venv
    echo Создайте его: python -m venv .venv
    pause
    exit /b 1
)

call ".venv\Scripts\activate.bat"

if not exist "config.env" (
    echo [ОШИБКА] Нет config.env
    echo Скопируйте .env.example в config.env и впишите BOT_TOKEN
    pause
    exit /b 1
)

findstr /b /c:"BOT_TOKEN=" config.env | findstr /v /c:"BOT_TOKEN=" >nul
if errorlevel 1 (
    findstr /r /c:"^BOT_TOKEN=." config.env >nul
    if errorlevel 1 (
        echo [ОШИБКА] BOT_TOKEN пустой в config.env
        pause
        exit /b 1
    )
)

echo [GenRatio] Применяю миграцию данных...
python -m bot.storage.migrate
if errorlevel 1 (
    echo [ПРЕДУПРЕЖДЕНИЕ] Миграция вернула ошибку, продолжаю запуск
)

echo [GenRatio] Запуск бота. Бот доступен в Telegram, пока окно открыто.
echo [GenRatio] Остановка - Ctrl+C или закрыть окно.
python -m bot.main

pause
endlocal
