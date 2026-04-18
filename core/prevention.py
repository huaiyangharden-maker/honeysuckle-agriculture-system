import yaml
from typing import Dict, List, Optional
from datetime import datetime


class PreventionRecommender:
    """
    Prevention recommendation system for honeysuckle diseases and pests.
    Provides structured prevention plans based on detection results.
    """
    def __init__(self, cfg=None):
        if cfg is None:
            cfg = self._default_config()

        self.recommendations = cfg.get('recommendations', self._default_recommendations())

        self.severity_thresholds = {
            'low': 1,
            'medium': 3,
            'high': 5
        }

    def _default_config(self):
        """
        Default configuration for prevention recommendations.
        """
        return {
            'recommendations': self._default_recommendations()
        }

    def _default_recommendations(self):
        """
        Default recommendations for all disease types.
        """
        return {
            "金银花白粉病": {
                'pesticide': '多菌灵可湿性粉剂',
                'concentration': '800-1000倍液',
                'period': '每7-10天喷施一次，连续2-3次',
                'tips': '注意通风透光，避免氮肥过量',
                'severity_multiplier': 1.0
            },
            "金银花叶斑病": {
                'pesticide': '代森锰锌可湿性粉剂',
                'concentration': '600-800倍液',
                'period': '每10-15天喷施一次，连续2-3次',
                'tips': '及时清除病叶，加强排水',
                'severity_multiplier': 1.0
            },
            "金银花锈病": {
                'pesticide': '粉锈宁乳油',
                'concentration': '1000-1500倍液',
                'period': '发病初期开始，每15天喷施一次',
                'tips': '增施磷钾肥，提高抗病力',
                'severity_multiplier': 1.1
            },
            "金银花细菌性斑点": {
                'pesticide': '农用链霉素可湿性粉剂',
                'concentration': '1000-2000倍液',
                'period': '发病初期开始，每7-10天喷施一次',
                'tips': '注意田间卫生，及时清除病残体',
                'severity_multiplier': 1.0
            },
            "金银花枯萎病": {
                'pesticide': '甲基立枯磷乳油',
                'concentration': '1000-1500倍液',
                'period': '发现病情时立即灌根处理',
                'tips': '拔除严重病株，对土壤进行消毒',
                'severity_multiplier': 1.3
            },
            "金银花腐烂病": {
                'pesticide': '甲基托布津可湿性粉剂',
                'concentration': '800-1000倍液',
                'period': '刮除病斑后涂抹，每7天一次',
                'tips': '保护伤口，防止病菌侵入',
                'severity_multiplier': 1.2
            }
        }

    def get_recommendation(self, disease_name: str, detection_count: int = 1,
                           severity: str = 'medium') -> Dict:
        """
        Get recommendation for a specific disease.
        Args:
            disease_name: name of the detected disease
            detection_count: number of detections
            severity: low, medium, or high
        Returns:
            dict with recommendation details
        """
        if disease_name not in self.recommendations:
            return {
                'disease': disease_name,
                'pesticide': '未知',
                'concentration': '未知',
                'period': '建议咨询专业人士',
                'tips': '无法提供具体建议',
                'severity': severity,
                'count': detection_count
            }

        rec = self.recommendations[disease_name].copy()
        rec['disease'] = disease_name
        rec['count'] = detection_count
        rec['severity'] = severity

        return rec

    def generate_prevention_plan(self, detections: List[Dict]) -> Dict:
        """
        Generate comprehensive prevention plan based on detection results.
        Args:
            detections: list of detection results from DiseaseDetector
        Returns:
            structured prevention plan
        """
        disease_counts = {}

        for det in detections:
            class_name = det.get('class_name', 'unknown')
            score = det.get('score', 0.5)

            if class_name not in disease_counts:
                disease_counts[class_name] = {
                    'count': 0,
                    'total_score': 0,
                    'max_score': 0
                }

            disease_counts[class_name]['count'] += 1
            disease_counts[class_name]['total_score'] += score
            disease_counts[class_name]['max_score'] = max(
                disease_counts[class_name]['max_score'], score
            )

        recommendations = []
        priority_order = []

        for disease, data in disease_counts.items():
            avg_score = data['total_score'] / data['count']
            severity = self._determine_severity(avg_score, data['count'])

            rec = self.get_recommendation(disease, data['count'], severity)

            if disease in self.recommendations:
                priority = self.recommendations[disease].get('severity_multiplier', 1.0)
                priority *= (1 + data['count'] * 0.1)
                rec['priority'] = priority
            else:
                rec['priority'] = 1.0

            recommendations.append(rec)

        recommendations.sort(key=lambda x: x.get('priority', 0), reverse=True)

        total_diseases = sum(d['count'] for d in recommendations)
        affected_types = len(recommendations)

        overall_severity = 'low'
        if total_diseases > 10 or affected_types > 4:
            overall_severity = 'high'
        elif total_diseases > 5 or affected_types > 2:
            overall_severity = 'medium'

        plan = {
            'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'summary': {
                'total_detections': total_diseases,
                'affected_types': affected_types,
                'overall_severity': overall_severity,
                'require_immediate_action': overall_severity == 'high'
            },
            'recommendations': recommendations,
            'general_tips': self._get_general_tips(overall_severity),
            'follow_up_schedule': self._generate_schedule(recommendations)
        }

        return plan

    def _determine_severity(self, avg_score: float, count: int) -> str:
        """
        Determine severity level based on detection statistics.
        """
        if count >= 5 or avg_score >= 0.8:
            return 'high'
        elif count >= 2 or avg_score >= 0.5:
            return 'medium'
        else:
            return 'low'

    def _get_general_tips(self, severity: str) -> List[str]:
        """
        Get general prevention tips based on severity.
        """
        tips = []

        if severity == 'high':
            tips.extend([
                '建议立即采取防治措施，优先处理高优先级病虫害',
                '增加巡查频率，每日观察病情变化',
                '考虑聘请专业植保人员协助处理',
                '做好防护措施，避免农药接触皮肤'
            ])
        elif severity == 'medium':
            tips.extend([
                '建议在3天内开始防治措施',
                '增加巡查频率，每2-3天观察一次',
                '准备必要的防治材料和设备',
                '记录病虫害发展情况'
            ])
        else:
            tips.extend([
                '继续观察，必要时进行预防性喷施',
                '保持田间通风透光',
                '加强肥水管理，增强植株抗病力',
                '定期巡查，发现问题及时处理'
            ])

        return tips

    def _generate_schedule(self, recommendations: List[Dict]) -> List[Dict]:
        """
        Generate follow-up schedule based on recommendations.
        """
        schedule = []
        base_date = datetime.now()

        for i, rec in enumerate(recommendations[:5]):
            schedule.append({
                'day': i * 7,
                'action': f"喷施{rec['pesticide']}",
                'target': rec['disease'],
                'concentration': rec['concentration'],
                'notes': rec['tips']
            })

        return schedule

    def export_plan_text(self, plan: Dict) -> str:
        """
        Export prevention plan as formatted text.
        """
        lines = []
        lines.append("=" * 50)
        lines.append("金银花病虫害防治方案")
        lines.append("=" * 50)
        lines.append(f"生成时间: {plan['timestamp']}")
        lines.append("")

        summary = plan['summary']
        lines.append("【总体评估】")
        lines.append(f"  检测到病虫害总数: {summary['total_detections']}")
        lines.append(f"  病虫害种类数: {summary['affected_types']}")
        lines.append(f"  整体严重程度: {summary['overall_severity']}")
        lines.append("")

        lines.append("【防治建议】")
        for i, rec in enumerate(plan['recommendations'], 1):
            lines.append(f"\n{i}. {rec['disease']}")
            lines.append(f"   农药类型: {rec['pesticide']}")
            lines.append(f"   使用浓度: {rec['concentration']}")
            lines.append(f"   施药周期: {rec['period']}")
            lines.append(f"   注意事项: {rec['tips']}")
            lines.append(f"   严重程度: {rec['severity']}")
            lines.append(f"   检测数量: {rec['count']}")

        lines.append("\n【一般性建议】")
        for tip in plan['general_tips']:
            lines.append(f"  - {tip}")

        lines.append("\n【用药安排】")
        for item in plan['follow_up_schedule']:
            lines.append(f"  第{item['day']}天: {item['action']} - {item['target']}")

        lines.append("")
        lines.append("=" * 50)

        return "\n".join(lines)


def create_prevention_recommender(cfg=None):
    """
    Factory function to create prevention recommender.
    """
    return PreventionRecommender(cfg)
