import numpy as np

#Used chatgpt for debugging and finding recall, f1_score
class ClassificationMetrics:
    def accuracy(self, y_true, y_pred):
        correct_predictions = np.sum(np.array(y_true) == np.array(y_pred))
        return correct_predictions / len(y_true)

    def precision_recall_f1(self, y_true, y_pred, average='macro'):
        unique_classes = np.unique(y_true)
        precisions, recalls, f1_scores = [], [], []

        for cls in unique_classes:
            tp = np.sum((y_pred == cls) & (y_true == cls))
            fp = np.sum((y_pred == cls) & (y_true != cls))
            fn = np.sum((y_pred != cls) & (y_true == cls))

            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0
            f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)

        if average == 'macro':
            return np.mean(precisions), np.mean(recalls), np.mean(f1_scores)
        elif average == 'micro':
            tp_total = np.sum([(y_pred == cls) & (y_true == cls) for cls in unique_classes])
            fp_total = np.sum([(y_pred == cls) & (y_true != cls) for cls in unique_classes])
            fn_total = np.sum([(y_pred != cls) & (y_true == cls) for cls in unique_classes])

            micro_precision = tp_total / (tp_total + fp_total)
            micro_recall = tp_total / (tp_total + fn_total)
            micro_f1 = (2 * micro_precision * micro_recall) / (micro_precision + micro_recall)

            return micro_precision, micro_recall, micro_f1

    def calculate_metrics(self, y_true, y_pred):
        accuracy = self.accuracy(y_true, y_pred)
        precision, recall, f1_macro = self.precision_recall_f1(y_true, y_pred, average='macro')
        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score(macro)": f1_macro
        }
