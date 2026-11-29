#!/usr/bin/env bash
python /home/diffi/workspace/rs_Project/src/reprocess.py &
pid=$!
echo "PID=$pid"

# 每 0.2 秒打印一次线程数（TID 数）
while kill -0 "$pid" 2>/dev/null; do
  # ts: 变量名；= 赋值；$(...) 命令替换；date 获取当前时间；+%H:%M:%S 是格式（+ 表示格式化，%H 小时，: 文字冒号，%M 分钟，: 文字冒号，%S 秒）
  ts=$(date +%H:%M:%S)
  # th: 变量名；= 赋值；$(...) 命令替换；ps 列进程；-T 显示线程；-p 指定 PID；"$pid" 引用变量并保留空格；| 管道；wc 计数；-l 统计行数
  th=$(ps -T -p "$pid" | wc -l) # 含表头，真实线程数约为 th-1
  echo "[$ts] threads=$((th-1))"
  sleep 0.2
done
echo "process exited"