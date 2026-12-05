@echo off
REM Run as Administrator once: lets the phone reach port 8443 on this laptop.
netsh advfirewall firewall add rule name="Receipt Digitizer 8443" dir=in action=allow protocol=TCP localport=8443
pause
