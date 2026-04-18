# 服务器部署指南

## 金银花长势监测及病虫害识别系统

**GitHub仓库**: [https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system](https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system)

**更新日期**: 2026-04-18

---

## 目录

1. [服务器环境准备](#服务器环境准备)
2. [系统部署步骤](#系统部署步骤)
3. [服务管理](#服务管理)
4. [安全配置](#安全配置)
5. [性能优化](#性能优化)
6. [监控与维护](#监控与维护)
7. [常见问题](#常见问题)

---

## 服务器环境准备

### 硬件要求

| 配置 | 最低要求 | 推荐配置 |
|------|----------|----------|
| CPU | 2核 | 4核及以上 |
| 内存 | 4GB | 8GB及以上 |
| 存储 | 20GB | 40GB及以上 |
| 网络 | 1Mbps | 5Mbps及以上 |

### 系统要求

- **操作系统**: Ubuntu 20.04/22.04 LTS 或 CentOS 7/8
- **Python**: 3.8+ (推荐 3.10+)
- **Web服务**: Flask (内置) 或 Nginx + Gunicorn (生产环境推荐)
- **数据库**: MySQL 5.7+ (可选，用于用户管理)

---

## 系统部署步骤

### 1. 安装系统依赖

#### Ubuntu
```bash
# 更新系统
sudo apt update
sudo apt upgrade -y

# 安装必要软件
sudo apt install -y python3 python3-pip python3-venv git curl wget
sudo apt install -y libgl1-mesa-glx libglib2.0-0

# 安装MySQL (可选)
sudo apt install -y mysql-server
```

#### CentOS
```bash
# 更新系统
sudo yum update -y

# 安装必要软件
sudo yum install -y python3 python3-pip python3-venv git curl wget
sudo yum install -y mesa-libGL glib2

# 安装MySQL (可选)
sudo yum install -y mysql-server
```

### 2. 克隆项目

```bash
# 克隆仓库
git clone https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system
cd honeysuckle-agriculture-system
```

### 3. 创建虚拟环境

```bash
# 创建虚拟环境
python3 -m venv venv

# 激活虚拟环境
source venv/bin/activate
```

### 4. 安装依赖

```bash
# 升级pip
pip install --upgrade pip

# 安装PyTorch (CPU版本)
pip install torch==1.13.1 torchvision==0.14.1

# 安装其他依赖
pip install -r requirements.txt
```

### 5. 配置数据库 (可选)

```bash
# 启动MySQL服务
sudo systemctl start mysql
sudo systemctl enable mysql

# 创建数据库和用户
mysql -u root -p

# 执行以下SQL语句
CREATE DATABASE honeysuckle_system CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
CREATE USER 'honeysuckle'@'localhost' IDENTIFIED BY 'your_password';
GRANT ALL PRIVILEGES ON honeysuckle_system.* TO 'honeysuckle'@'localhost';
FLUSH PRIVILEGES;
EXIT;

# 修改数据库配置
# 编辑 web/app.py 中的 DB_CONFIG
```

### 6. 启动服务

#### 方法一：直接运行 (开发环境)
```bash
# 前台运行
python web/app.py

# 后台运行
nohup python web/app.py > /var/log/honeysuckle_web.log 2>&1 &
```

#### 方法二：使用Gunicorn (生产环境推荐)
```bash
# 安装Gunicorn
pip install gunicorn

# 启动服务
nohup gunicorn -w 4 -b 0.0.0.0:5000 web.app:app > /var/log/honeysuckle_web.log 2>&1 &
```

#### 方法三：使用systemd管理 (推荐)

创建服务文件：
```bash
sudo nano /etc/systemd/system/honeysuckle.service
```

内容如下：
```ini
[Unit]
Description=Honeysuckle Agriculture System
After=network.target

[Service]
User=root
WorkingDirectory=/root/honeysuckle-agriculture-system
ExecStart=/root/honeysuckle-agriculture-system/venv/bin/gunicorn -w 4 -b 0.0.0.0:5000 web.app:app
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
```

启动服务：
```bash
sudo systemctl daemon-reload
sudo systemctl start honeysuckle
sudo systemctl enable honeysuckle
```

---

## 服务管理

### 查看服务状态

```bash
# 方法一：直接查看进程
ps aux | grep python
ps aux | grep gunicorn

# 方法二：使用systemd
sudo systemctl status honeysuckle

# 方法三：查看端口
netstat -tlnp | grep :5000
```

### 重启服务

```bash
# 方法一：直接重启
pkill -f "python web/app.py"
pkill -f "gunicorn"
nohup python web/app.py > /var/log/honeysuckle_web.log 2>&1 &

# 方法二：使用systemd
sudo systemctl restart honeysuckle
```

### 停止服务

```bash
# 方法一：直接停止
pkill -f "python web/app.py"
pkill -f "gunicorn"

# 方法二：使用systemd
sudo systemctl stop honeysuckle
```

### 查看日志

```bash
# 查看应用日志
tail -f /var/log/honeysuckle_web.log

# 查看系统日志 (使用systemd时)
sudo journalctl -u honeysuckle -f
```

---

## 安全配置

### 1. 防火墙配置

```bash
# Ubuntu/Debian
sudo ufw allow 5000/tcp
sudo ufw enable

# CentOS
sudo firewall-cmd --zone=public --add-port=5000/tcp --permanent
sudo firewall-cmd --reload
```

### 2. 阿里云安全组

1. 登录阿里云控制台
2. 进入 ECS → 实例 → 安全组
3. 添加入方向规则：
   - 端口范围：5000/5000
   - 授权对象：0.0.0.0/0 (或特定IP)
   - 协议：TCP

### 3. HTTPS配置 (可选)

使用Nginx作为反向代理并配置SSL：

```bash
# 安装Nginx
sudo apt install nginx

# 创建配置文件
sudo nano /etc/nginx/sites-available/honeysuckle
```

配置内容：
```nginx
server {
    listen 80;
    server_name your_domain.com;
    return 301 https://$host$request_uri;
}

server {
    listen 443 ssl;
    server_name your_domain.com;
    
    ssl_certificate /etc/letsencrypt/live/your_domain.com/fullchain.pem;
    ssl_certificate_key /etc/letsencrypt/live/your_domain.com/privkey.pem;
    
    location / {
        proxy_pass http://localhost:5000;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
    }
}
```

启用配置：
```bash
sudo ln -s /etc/nginx/sites-available/honeysuckle /etc/nginx/sites-enabled/
sudo nginx -t
sudo systemctl restart nginx
```

---

## 性能优化

### 1. 内存优化

```bash
# 调整Python内存限制
export OMP_NUM_THREADS=4
export MALLOC_TRIM_THRESHOLD_=100000
```

### 2. 并发优化

```bash
# 调整Gunicorn工作进程数
# 根据CPU核心数设置，一般为核心数的2-4倍
nohup gunicorn -w 4 -b 0.0.0.0:5000 web.app:app > /var/log/honeysuckle_web.log 2>&1 &
```

### 3. 模型优化

```bash
# 导出ONNX模型 (可选)
python -c "
import torch
model = torch.load('outputs/金银花病害识别/best_model.pth')
torch.onnx.export(model, torch.randn(1, 3, 640, 640), 'model.onnx')
"
```

### 4. 缓存优化

在 `web/app.py` 中添加缓存：
```python
from flask_caching import Cache

cache = Cache(app, config={'CACHE_TYPE': 'simple'})

@app.route('/api/statistics')
@cache.cached(timeout=300)
def get_statistics():
    # 原有代码
```

---

## 监控与维护

### 1. 定期备份

```bash
# 创建备份脚本
cat > /root/backup_honeysuckle.sh << 'EOF'
#!/bin/bash

BACKUP_DIR="/root/backups"
DATE=$(date +"%Y%m%d_%H%M%S")

mkdir -p $BACKUP_DIR

# 备份代码
tar -czvf $BACKUP_DIR/honeysuckle_code_$DATE.tar.gz /root/honeysuckle-agriculture-system --exclude='venv' --exclude='outputs' --exclude='uploads'

# 备份数据库 (可选)
mysqldump -u root -p honeysuckle_system > $BACKUP_DIR/honeysuckle_db_$DATE.sql

echo "Backup completed: $BACKUP_DIR/honeysuckle_code_$DATE.tar.gz"
EOF

# 添加执行权限
chmod +x /root/backup_honeysuckle.sh

# 执行备份
/root/backup_honeysuckle.sh

# 添加到crontab (每天凌晨2点执行)
crontab -e
# 添加以下行
0 2 * * * /root/backup_honeysuckle.sh
```

### 2. 日志轮转

```bash
# 创建日志轮转配置
sudo nano /etc/logrotate.d/honeysuckle
```

内容：
```
/var/log/honeysuckle_web.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
    postrotate
        systemctl reload honeysuckle > /dev/null 2>&1 || true
    endscript
}
```

### 3. 健康检查

```bash
# 创建健康检查脚本
cat > /root/check_honeysuckle.sh << 'EOF'
#!/bin/bash

# 检查服务是否运行
if netstat -tlnp | grep :5000 > /dev/null; then
    echo "Honeysuckle service is running"
else
    echo "Honeysuckle service is not running, restarting..."
    systemctl restart honeysuckle
fi
EOF

# 添加执行权限
chmod +x /root/check_honeysuckle.sh

# 执行检查
/root/check_honeysuckle.sh

# 添加到crontab (每5分钟执行一次)
crontab -e
# 添加以下行
*/5 * * * * /root/check_honeysuckle.sh
```

---

## 常见问题

### Q1: 服务无法启动

**原因**: 端口被占用或依赖缺失

**解决方案**:
```bash
# 检查端口占用
netstat -tlnp | grep :5000

# 停止占用端口的进程
kill -9 $(netstat -tlnp | grep :5000 | awk '{print $7}' | cut -d'/' -f1)

# 检查依赖
pip install -r requirements.txt
```

### Q2: 内存不足

**原因**: 服务器内存配置过低

**解决方案**:
```bash
# 增加虚拟内存
sudo dd if=/dev/zero of=/swapfile bs=1G count=4
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile

# 永久启用
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab
```

### Q3: 数据库连接失败

**原因**: MySQL服务未启动或配置错误

**解决方案**:
```bash
# 启动MySQL
sudo systemctl start mysql

# 检查连接
mysql -u root -p

# 检查配置文件中的数据库参数
```

### Q4: 图片上传失败

**原因**: 目录权限不足

**解决方案**:
```bash
# 设置正确权限
sudo chmod -R 755 /root/honeysuckle-agriculture-system/uploads
sudo chmod -R 755 /root/honeysuckle-agriculture-system/results
```

### Q5: 模型加载失败

**原因**: 模型文件不存在或路径错误

**解决方案**:
```bash
# 检查模型文件
ls -la /root/honeysuckle-agriculture-system/outputs/金银花病害识别/

# 确保模型文件存在
best_model.pth
```

---

## 技术支持

- **GitHub Issues**: [https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system/issues](https://github.com/huaiyangharden-maker/honeysuckle-agriculture-system/issues)
- **Email**: support@honeysuckle-agri.com

---

**文档版本**: 1.0
**作者**: 金银花智慧农业研发团队