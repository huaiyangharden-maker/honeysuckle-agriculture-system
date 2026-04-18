import os
import json
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from collections import defaultdict

class VisualizationGenerator:
    """
    Generate visualization charts for detection statistics.
    Supports bar charts, line charts, and pie charts.
    """
    def __init__(self, output_dir='outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_disease_bar_chart(self, disease_counts, output_path=None):
        """
        Generate bar chart for disease distribution.
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, 'disease_distribution.png')

        if not disease_counts:
            return None

        diseases = list(disease_counts.keys())
        counts = list(disease_counts.values())

        plt.figure(figsize=(12, 6))
        colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(diseases)))

        bars = plt.bar(range(len(diseases)), counts, color=colors)

        plt.xlabel('病虫害类型', fontsize=12)
        plt.ylabel('检测数量', fontsize=12)
        plt.title('金银花病虫害分布统计', fontsize=14, fontweight='bold')
        plt.xticks(range(len(diseases)), [d.replace('金银花', '') for d in diseases],
                   rotation=45, ha='right')

        for bar, count in zip(bars, counts):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(count)}',
                    ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_health_pie_chart(self, health_distribution, output_path=None):
        """
        Generate pie chart for health level distribution.
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, 'health_distribution.png')

        if not health_distribution or sum(health_distribution.values()) == 0:
            return None

        labels = ['一级(优秀)', '二级(良好)', '三级(一般)', '四级(较差)', '五级(差)']
        colors = ['#2ecc71', '#27ae60', '#f39c12', '#e67e22', '#e74c3c']
        sizes = [health_distribution.get(i, 0) for i in range(1, 6)]

        plt.figure(figsize=(10, 8))
        wedges, texts, autotexts = plt.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct='%1.1f%%',
            startangle=90,
            explode=[0.05 if s > 0 else 0 for s in sizes]
        )

        for autotext in autotexts:
            autotext.set_fontsize(10)
            autotext.set_fontweight('bold')

        plt.title('金银花健康度分布统计', fontsize=14, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_trend_line_chart(self, historical_data, output_path=None):
        """
        Generate line chart showing detection trends over time.
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, 'detection_trend.png')

        if not historical_data:
            return None

        dates = [item['date'] for item in historical_data]
        total_detections = [item['total'] for item in historical_data]

        plt.figure(figsize=(14, 6))
        plt.plot(dates, total_detections, marker='o', linewidth=2,
                markersize=6, color='#667eea', label='检测总数')

        for i, (date, total) in enumerate(zip(dates, total_detections)):
            if i % 3 == 0:
                plt.annotate(f'{total}', (date, total),
                            textcoords="offset points",
                            xytext=(0, 10), ha='center', fontsize=9)

        plt.xlabel('日期', fontsize=12)
        plt.ylabel('检测数量', fontsize=12)
        plt.title('病虫害检测趋势', fontsize=14, fontweight='bold')
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha='right')

        if len(dates) > 7:
            tick_positions = range(0, len(dates), len(dates) // 7)
            plt.xticks([dates[i] for i in tick_positions])

        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path

    def generate_coverage_histogram(self, coverage_ratios, output_path=None):
        """
        Generate histogram for coverage ratio distribution.
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, 'coverage_histogram.png')

        if not coverage_ratios:
            return None

        plt.figure(figsize=(10, 6))
        n, bins, patches = plt.hist(coverage_ratios, bins=20, color='#27ae60',
                                     edgecolor='white', alpha=0.8)

        for i, patch in enumerate(patches):
            if bins[i] < 0.5:
                patch.set_facecolor('#e74c3c')
            elif bins[i] < 0.7:
                patch.set_facecolor('#f39c12')
            else:
                patch.set_facecolor('#2ecc71')

        plt.xlabel('覆盖率', fontsize=12)
        plt.ylabel('样本数量', fontsize=12)
        plt.title('金银花覆盖率分布', fontsize=14, fontweight='bold')
        plt.axvline(x=np.mean(coverage_ratios), color='red', linestyle='--',
                   label=f'平均值: {np.mean(coverage_ratios):.2%}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()

        return output_path


class StatisticsManager:
    """
    Manage and analyze detection statistics.
    """
    def __init__(self, storage_path='outputs'):
        self.storage_path = storage_path
        self.statistics_file = os.path.join(storage_path, 'statistics.json')
        os.makedirs(storage_path, exist_ok=True)
        self.statistics = self._load_statistics()

    def _load_statistics(self):
        """
        Load statistics from file.
        """
        if os.path.exists(self.statistics_file):
            with open(self.statistics_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        return {
            'total_analyses': 0,
            'total_detections': 0,
            'disease_counts': {},
            'health_distribution': {1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
            'coverage_distribution': {1: 0, 2: 0, 3: 0, 4: 0},
            'historical_records': []
        }

    def _save_statistics(self):
        """
        Save statistics to file.
        """
        with open(self.statistics_file, 'w', encoding='utf-8') as f:
            json.dump(self.statistics, f, ensure_ascii=False, indent=2)

    def update_statistics(self, result):
        """
        Update statistics with new analysis result.
        """
        self.statistics['total_analyses'] += 1

        detection = result.get('disease_detection', {})
        self.statistics['total_detections'] += detection.get('total_detections', 0)

        for disease, count in detection.get('disease_counts', {}).items():
            self.statistics['disease_counts'][disease] = \
                self.statistics['disease_counts'].get(disease, 0) + count

        growth = result.get('growth_assessment', {})

        health_level = growth.get('health_level', 3)
        if 1 <= health_level <= 5:
            self.statistics['health_distribution'][health_level] += 1

        coverage_level = growth.get('coverage_level', 3)
        if 1 <= coverage_level <= 4:
            self.statistics['coverage_distribution'][coverage_level] += 1

        self.statistics['historical_records'].append({
            'timestamp': result.get('timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S')),
            'disease_counts': detection.get('disease_counts', {}),
            'health_level': health_level,
            'coverage_ratio': growth.get('coverage_ratio', 0),
            'combined_score': growth.get('combined_score', 0)
        })

        if len(self.statistics['historical_records']) > 1000:
            self.statistics['historical_records'] = \
                self.statistics['historical_records'][-1000:]

        self._save_statistics()

    def get_statistics(self):
        """
        Get current statistics.
        """
        return self.statistics

    def get_disease_statistics(self):
        """
        Get disease-specific statistics.
        """
        return self.statistics['disease_counts']

    def get_health_statistics(self):
        """
        Get health distribution statistics.
        """
        return self.statistics['health_distribution']

    def get_historical_data(self, days=30):
        """
        Get historical data for the specified number of days.
        """
        cutoff_date = datetime.now() - timedelta(days=days)

        filtered_records = [
            r for r in self.statistics['historical_records']
            if datetime.strptime(r['timestamp'], '%Y-%m-%d %H:%M:%S') >= cutoff_date
        ]

        daily_data = defaultdict(lambda: {'total': 0, 'diseases': defaultdict(int)})

        for record in filtered_records:
            date = record['timestamp'].split(' ')[0]
            daily_data[date]['total'] += sum(record['disease_counts'].values())
            for disease, count in record['disease_counts'].items():
                daily_data[date]['diseases'][disease] += count

        result = []
        for date in sorted(daily_data.keys()):
            item = daily_data[date].copy()
            item['date'] = date
            result.append(item)

        return result

    def export_to_csv(self, output_path=None):
        """
        Export statistics to CSV file.
        """
        if output_path is None:
            output_path = os.path.join(self.storage_path, 'statistics_export.csv')

        df = pd.DataFrame(self.statistics['historical_records'])
        df.to_csv(output_path, index=False, encoding='utf-8-sig')

        return output_path

    def clear_statistics(self):
        """
        Clear all statistics.
        """
        self.statistics = {
            'total_analyses': 0,
            'total_detections': 0,
            'disease_counts': {},
            'health_distribution': {1: 0, 2: 0, 3: 0, 4: 0, 5: 0},
            'coverage_distribution': {1: 0, 2: 0, 3: 0, 4: 0},
            'historical_records': []
        }
        self._save_statistics()


class ReportGenerator:
    """
    Generate analysis reports in various formats.
    """
    def __init__(self, output_dir='outputs'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    def generate_text_report(self, statistics, output_path=None):
        """
        Generate text format report.
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, f'report_{datetime.now().strftime("%Y%m%d")}.txt')

        lines = []
        lines.append("=" * 60)
        lines.append("金银花长势监测及病虫害识别系统 - 分析报告")
        lines.append("=" * 60)
        lines.append(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")

        lines.append("【总体统计】")
        lines.append(f"  总分析次数: {statistics.get('total_analyses', 0)}")
        lines.append(f"  检测到的病虫害总数: {statistics.get('total_detections', 0)}")
        lines.append("")

        lines.append("【病虫害分布】")
        disease_counts = statistics.get('disease_counts', {})
        if disease_counts:
            sorted_diseases = sorted(disease_counts.items(), key=lambda x: x[1], reverse=True)
            for disease, count in sorted_diseases:
                lines.append(f"  {disease}: {count}次")
        else:
            lines.append("  暂无数据")
        lines.append("")

        lines.append("【健康度分布】")
        health_dist = statistics.get('health_distribution', {})
        levels = ['一级(优秀)', '二级(良好)', '三级(一般)', '四级(较差)', '五级(差)']
        for i, level in enumerate(levels, 1):
            count = health_dist.get(i, 0)
            lines.append(f"  {level}: {count}次")
        lines.append("")

        lines.append("【覆盖率分布】")
        coverage_dist = statistics.get('coverage_distribution', {})
        coverage_levels = ['覆盖率>90%', '覆盖率70%-90%', '覆盖率50%-70%', '覆盖率<50%']
        for i, level in enumerate(coverage_levels, 1):
            count = coverage_dist.get(i, 0)
            lines.append(f"  {level}: {count}次")
        lines.append("")

        lines.append("=" * 60)
        lines.append("报告结束")
        lines.append("=" * 60)

        content = "\n".join(lines)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(content)

        return output_path

    def generate_html_report(self, statistics, output_path=None):
        """
        Generate HTML format report.
        """
        if output_path is None:
            output_path = os.path.join(self.output_dir, f'report_{datetime.now().strftime("%Y%m%d")}.html')

        html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>金银花病虫害分析报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 40px; background: #f5f5f5; }}
        .container {{ max-width: 1000px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); }}
        h1 {{ color: #2c3e50; border-bottom: 3px solid #667eea; padding-bottom: 10px; }}
        h2 {{ color: #34495e; margin-top: 30px; border-left: 4px solid #667eea; padding-left: 10px; }}
        .stat-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 20px; margin: 20px 0; }}
        .stat-card {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 20px; border-radius: 10px; text-align: center; }}
        .stat-number {{ font-size: 2.5em; font-weight: bold; }}
        table {{ width: 100%; border-collapse: collapse; margin: 20px 0; }}
        th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
        th {{ background: #667eea; color: white; }}
        tr:hover {{ background: #f5f5f5; }}
        .footer {{ text-align: center; margin-top: 30px; color: #7f8c8d; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🌿 金银花长势监测及病虫害识别系统 - 分析报告</h1>
        <p>生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>

        <h2>总体统计</h2>
        <div class="stat-grid">
            <div class="stat-card">
                <p>总分析次数</p>
                <p class="stat-number">{statistics.get('total_analyses', 0)}</p>
            </div>
            <div class="stat-card">
                <p>检测到的病虫害总数</p>
                <p class="stat-number">{statistics.get('total_detections', 0)}</p>
            </div>
        </div>

        <h2>病虫害分布</h2>
        <table>
            <tr><th>病虫害类型</th><th>检测次数</th></tr>
"""

        disease_counts = statistics.get('disease_counts', {})
        if disease_counts:
            sorted_diseases = sorted(disease_counts.items(), key=lambda x: x[1], reverse=True)
            for disease, count in sorted_diseases:
                html_content += f"<tr><td>{disease}</td><td>{count}</td></tr>"
        else:
            html_content += "<tr><td colspan='2'>暂无数据</td></tr>"

        html_content += """
        </table>

        <h2>健康度分布</h2>
        <table>
            <tr><th>健康等级</th><th>样本数量</th></tr>
"""

        health_dist = statistics.get('health_distribution', {})
        levels = ['一级(优秀)', '二级(良好)', '三级(一般)', '四级(较差)', '五级(差)']
        for i, level in enumerate(levels, 1):
            count = health_dist.get(i, 0)
            html_content += f"<tr><td>{level}</td><td>{count}</td></tr>"

        html_content += """
        </table>

        <div class="footer">
            <p>本报告由金银花长势监测及病虫害识别智慧农业系统自动生成</p>
        </div>
    </div>
</body>
</html>
"""

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        return output_path


def create_visualization_generator(output_dir='outputs'):
    """
    Factory function to create visualization generator.
    """
    return VisualizationGenerator(output_dir)


def create_statistics_manager(storage_path='outputs'):
    """
    Factory function to create statistics manager.
    """
    return StatisticsManager(storage_path)


def create_report_generator(output_dir='outputs'):
    """
    Factory function to create report generator.
    """
    return ReportGenerator(output_dir)
