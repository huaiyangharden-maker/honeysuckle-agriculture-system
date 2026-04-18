let currentFile = null;
let currentPage = 1;

document.addEventListener('DOMContentLoaded', function() {
    initTabs();
    initUpload();
    initHistory();
    initStatistics();
});

function initTabs() {
    const tabBtns = document.querySelectorAll('.tab-btn');
    const sections = document.querySelectorAll('.section');

    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            const tabId = btn.dataset.tab;

            tabBtns.forEach(b => b.classList.remove('active'));
            btn.classList.add('active');

            sections.forEach(s => s.classList.remove('active'));
            document.getElementById(`${tabId}-section`).classList.add('active');

            if (tabId === 'statistics') {
                loadStatistics();
            }
        });
    });
}

function initUpload() {
    const uploadArea = document.getElementById('upload-area');
    const fileInput = document.getElementById('file-input');
    const uploadBtn = document.getElementById('upload-btn');

    uploadArea.addEventListener('click', () => fileInput.click());

    uploadArea.addEventListener('dragover', (e) => {
        e.preventDefault();
        uploadArea.classList.add('dragover');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('dragover');
    });

    uploadArea.addEventListener('drop', (e) => {
        e.preventDefault();
        uploadArea.classList.remove('dragover');
        const files = e.dataTransfer.files;
        if (files.length > 0) {
            currentFile = files[0];
            fileInput.files = files;
            // 显示图片插入完成提示
            alert('图片已成功插入，可以开始检测');
        }
    });

    fileInput.addEventListener('change', (e) => {
        if (e.target.files.length > 0) {
            currentFile = e.target.files[0];
            // 显示图片插入完成提示
            alert('图片已成功插入，可以开始检测');
        }
    });

    uploadBtn.addEventListener('click', uploadImage);
}

async function uploadImage() {
    if (!currentFile) {
        alert('请先选择图像文件');
        return;
    }

    const loading = document.getElementById('loading');
    loading.style.display = 'flex';

    const formData = new FormData();
    formData.append('file', currentFile);

    try {
        const response = await fetch('/upload', {
            method: 'POST',
            body: formData
        });

        if (response.status === 401) {
            loading.style.display = 'none';
            alert('请先登录');
            window.location.href = '/login';
            return;
        }

        const result = await response.json();

        loading.style.display = 'none';

        if (result.error) {
            alert('分析失败: ' + result.error);
            return;
        }

        displayResults(result);
        loadHistory();
        loadStatistics();
    } catch (error) {
        loading.style.display = 'none';
        alert('上传失败: ' + error.message);
    }
}

function displayResults(result) {
    const resultContainer = document.getElementById('result-container');
    resultContainer.style.display = 'block';

    if (result.is_honeysuckle === false) {
        document.getElementById('growth-result').innerHTML = `
            <div style="text-align: center; padding: 30px 20px;">
                <div style="font-size: 60px; margin-bottom: 20px;">⚠️</div>
                <h3 style="color: #e65100; margin-bottom: 15px;">⚠️ 警告：非金银花植物</h3>
                <p style="color: #666; font-size: 14px; line-height: 1.6;">
                    您上传的图片不是金银花植物，<br>
                    无法进行健康评估和病害检测。<br><br>
                    请上传金银花植物的图片重新进行检测。
                </p>
            </div>
        `;

        document.getElementById('detection-result').innerHTML = `
            <div style="text-align: center; padding: 20px;">
                <span class="disease-tag" style="background: #e65100; font-size: 16px; padding: 10px 20px;">
                    ❌ 非金银花植物
                </span>
            </div>
        `;

        document.getElementById('prevention-result').innerHTML = `
            <div style="text-align: center; padding: 20px; color: #888;">
                请重新上传金银花图片进行检测
            </div>
        `;

        document.getElementById('annotated-image').src = 'data:image/jpeg;base64,' + result.annotated_image;
        return;
    }

    const growthResult = result.growth_assessment;
    const detectionResult = result.disease_detection;
    const preventionResult = result.prevention_plan;

    document.getElementById('growth-result').innerHTML = `
        <div class="result-item">
            <span class="result-label">健康评分:</span>
            <span class="result-value">${growthResult.health_score.toFixed(1)}分</span>
        </div>
        <div class="result-item">
            <span class="result-label">健康等级:</span>
            <span class="health-level health-${growthResult.health_level}">${growthResult.health_name}</span>
        </div>
        <div class="result-item">
            <span class="result-label">覆盖率:</span>
            <span class="result-value">${(growthResult.coverage_ratio * 100).toFixed(1)}%</span>
        </div>
        <div class="result-item">
            <span class="result-label">覆盖率等级:</span>
            <span class="result-value">${growthResult.coverage_name}</span>
        </div>
        <div class="result-item">
            <span class="result-label">生长阶段:</span>
            <span class="result-value">${growthResult.stage_name}</span>
        </div>
        <div class="result-item">
            <span class="result-label">综合评分:</span>
            <span class="result-value">${growthResult.combined_score.toFixed(1)}分</span>
        </div>
    `;

    let detectionHtml = `
        <div class="result-item">
            <span class="result-label">检测总数:</span>
            <span class="result-value">${detectionResult.total_detections}个</span>
        </div>
    `;

    if (detectionResult.total_detections > 0) {
        detectionHtml += '<div class="result-item"><span class="result-label">病虫害类型:</span></div>';
        for (const [disease, count] of Object.entries(detectionResult.disease_counts)) {
            detectionHtml += `<span class="disease-tag">${disease}: ${count}个</span>`;
        }
    } else {
        detectionHtml += '<div class="result-item"><span class="result-value">未检测到病虫害</span></div>';
    }

    document.getElementById('detection-result').innerHTML = detectionHtml;

    let preventionHtml = `
        <div class="result-item">
            <span class="result-label">整体严重程度:</span>
            <span class="result-value">${preventionResult.summary.overall_severity}</span>
        </div>
        <div class="result-item">
            <span class="result-label">建议:</span>
            <span class="result-value">${preventionResult.summary.require_immediate_action ? '需要立即处理' : '常规管理'}</span>
        </div>
    `;

    if (preventionResult.recommendations && preventionResult.recommendations.length > 0) {
        preventionHtml += '<h4 style="margin: 15px 0 10px; color: #1a5f2a;">推荐防治方案:</h4>';
        preventionResult.recommendations.forEach((rec, index) => {
            preventionHtml += `
                <div style="background: #f8fff8; padding: 10px; border-radius: 8px; margin-bottom: 10px; border-left: 3px solid #2d8f3c;">
                    <strong>${index + 1}. ${rec.disease}</strong><br>
                    <span style="color: #666;">农药:</span> ${rec.pesticide}<br>
                    <span style="color: #666;">浓度:</span> ${rec.concentration}<br>
                    <span style="color: #666;">周期:</span> ${rec.period}<br>
                    <span style="color: #666;">提示:</span> ${rec.tips}
                </div>
            `;
        });
    }

    if (preventionResult.general_tips && preventionResult.general_tips.length > 0) {
        preventionHtml += '<h4 style="margin: 15px 0 10px; color: #1a5f2a;">管理建议:</h4><ul style="padding-left: 20px;">';
        preventionResult.general_tips.forEach(tip => {
            preventionHtml += `<li style="margin-bottom: 5px; color: #555;">${tip}</li>`;
        });
        preventionHtml += '</ul>';
    }

    document.getElementById('prevention-result').innerHTML = preventionHtml;

    document.getElementById('annotated-image').src = 'data:image/jpeg;base64,' + result.annotated_image;
}

function initHistory() {
    const filterBtn = document.getElementById('filter-btn');
    const clearBtn = document.getElementById('clear-history-btn');

    filterBtn.addEventListener('click', () => {
        currentPage = 1;
        loadHistory();
    });

    clearBtn.addEventListener('click', async () => {
        if (!confirm('确定要清空所有历史记录吗？')) return;

        try {
            const response = await fetch('/clear_history', { method: 'POST' });
            if (response.status === 401) {
                alert('请先登录');
                window.location.href = '/login';
                return;
            }
            loadHistory();
            loadStatistics();
        } catch (error) {
            alert('清空失败: ' + error.message);
        }
    });

    loadHistory();
}

async function loadHistory() {
    const diseaseFilter = document.getElementById('disease-filter').value;
    const startDate = document.getElementById('start-date').value;
    const endDate = document.getElementById('end-date').value;

    let url = `/history?page=${currentPage}&per_page=10`;
    if (diseaseFilter) url += `&disease_type=${encodeURIComponent(diseaseFilter)}`;
    if (startDate) url += `&start_date=${startDate}`;
    if (endDate) url += `&end_date=${endDate}`;

    try {
        const response = await fetch(url);
        if (response.status === 401) {
            alert('请先登录');
            window.location.href = '/login';
            return;
        }
        const data = await response.json();

        displayHistory(data);
        displayPagination(data);
    } catch (error) {
        console.error('加载历史记录失败:', error);
    }
}

function displayHistory(data) {
    const historyList = document.getElementById('history-list');

    if (data.records.length === 0) {
        historyList.innerHTML = '<p class="no-data">暂无历史记录</p>';
        return;
    }

    historyList.innerHTML = data.records.map(record => {
        const result = record.result;
        const growth = result.growth_assessment;
        const detection = result.disease_detection;

        return `
            <div class="history-item">
                <div class="history-item-header">
                    <span class="history-item-time">📅 ${record.timestamp}</span>
                    <span class="health-level health-${growth.health_level}">${growth.health_name}</span>
                </div>
                <div class="history-item-details">
                    <p><strong>综合评分:</strong> ${growth.combined_score.toFixed(1)}分 | <strong>覆盖率:</strong> ${(growth.coverage_ratio * 100).toFixed(1)}%</p>
                    <p><strong>检测到病虫害:</strong> ${detection.total_detections}个 ${
                        detection.total_detections > 0
                            ? '(' + Object.entries(detection.disease_counts).map(([k,v]) => k + ':' + v).join(', ') + ')'
                            : ''
                    }</p>
                </div>
            </div>
        `;
    }).join('');
}

function displayPagination(data) {
    const pagination = document.getElementById('pagination');
    if (data.total_pages <= 1) {
        pagination.innerHTML = '';
        return;
    }

    let html = '';

    if (currentPage > 1) {
        html += `<button onclick="goToPage(${currentPage - 1})">上一页</button>`;
    }

    for (let i = 1; i <= data.total_pages; i++) {
        html += `<button class="${i === currentPage ? 'active' : ''}" onclick="goToPage(${i})">${i}</button>`;
    }

    if (currentPage < data.total_pages) {
        html += `<button onclick="goToPage(${currentPage + 1})">下一页</button>`;
    }

    pagination.innerHTML = html;
}

function goToPage(page) {
    currentPage = page;
    loadHistory();
}

async function initStatistics() {
}

async function loadStatistics() {
    try {
        const response = await fetch('/statistics');
        if (response.status === 401) {
            alert('请先登录');
            window.location.href = '/login';
            return;
        }
        const data = await response.json();

        document.getElementById('total-analyses').textContent = data.total_analyses;
        document.getElementById('total-detections').textContent = data.total_detections;

        displayDiseaseChart(data.disease_counts);
        displayHealthChart(data.health_distribution);
    } catch (error) {
        console.error('加载统计数据失败:', error);
    }
}

function displayDiseaseChart(diseaseCounts) {
    const chartContainer = document.getElementById('disease-chart');

    if (Object.keys(diseaseCounts).length === 0) {
        chartContainer.innerHTML = '<p class="no-data">暂无数据</p>';
        return;
    }

    const labels = Object.keys(diseaseCounts);
    const values = Object.values(diseaseCounts);

    const maxValue = Math.max(...values);

    let html = '<div style="display: flex; align-items: flex-end; gap: 10px; height: 200px; padding: 20px 0;">';
    labels.forEach((label, index) => {
        const height = (values[index] / maxValue) * 150;
        html += `
            <div style="flex: 1; text-align: center;">
                <div style="height: ${height}px; background: linear-gradient(135deg, #1a5f2a 0%, #2d8f3c 100%); border-radius: 5px 5px 0 0; min-height: 10px;"></div>
                <p style="font-size: 0.8em; margin-top: 5px;">${label.replace('金银花', '')}</p>
                <p style="font-size: 0.9em; font-weight: bold;">${values[index]}</p>
            </div>
        `;
    });
    html += '</div>';

    chartContainer.innerHTML = html;
}

function displayHealthChart(healthDistribution) {
    const chartContainer = document.getElementById('health-chart');

    const levels = ['一级(优秀)', '二级(良好)', '三级(一般)', '四级(较差)', '五级(差)'];
    const colors = ['#2ecc71', '#27ae60', '#f39c12', '#e67e22', '#e74c3c'];

    const total = Object.values(healthDistribution).reduce((a, b) => a + b, 0);

    if (total === 0) {
        chartContainer.innerHTML = '<p class="no-data">暂无数据</p>';
        return;
    }

    let html = '<div style="display: flex; gap: 15px; padding: 20px 0; justify-content: center;">';
    levels.forEach((level, index) => {
        const count = healthDistribution[index + 1] || 0;
        const percentage = ((count / total) * 100).toFixed(1);
        html += `
            <div style="text-align: center; min-width: 100px;">
                <div style="width: 60px; height: 60px; border-radius: 50%; background: ${colors[index]}; display: flex; align-items: center; justify-content: center; color: white; font-weight: bold; margin: 0 auto;">${percentage}%</div>
                <p style="margin-top: 10px; font-size: 0.9em;">${level}</p>
                <p style="font-weight: bold;">${count}次</p>
            </div>
        `;
    });
    html += '</div>';

    chartContainer.innerHTML = html;
}