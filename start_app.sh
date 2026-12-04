
#!/usr/bin/env bash

set -e

cd /mnt/d/MIPE-PoC

source "$HOME/mipe-env/bin/activate"

# 安全输入数据库密码
read -rsp "PostgreSQL password: " MIPE_PG_PASSWORD
echo

if [ -z "$MIPE_PG_PASSWORD" ]; then
    echo "ERROR: Database password is empty."
    exit 1
fi

export MIPE_PG_PASSWORD

# 检查数据库连接
python -c "
from src.pg_connection import connect_postgres

with connect_postgres() as conn:
    print('Database connection:', conn.execute(
        'SELECT current_database(), current_user'
    ).fetchone())
"

# 启动Streamlit
python -m streamlit run app.py \
    --server.address 127.0.0.1 \
    --server.port 8501 \
    --server.maxUploadSize 20 \
    --server.headless true \
    --browser.gatherUsageStats false
