@echo off
echo 正在启动学生成绩分析与预测系统...
echo.
echo 请在浏览器中访问以下地址：
echo http://localhost:8502
echo.
streamlit run first.py --server.port 8502
pause