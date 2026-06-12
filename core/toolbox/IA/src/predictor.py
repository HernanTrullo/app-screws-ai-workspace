"""
Predictor unificado de cinemática inversa.
Integra MDN + Refinamiento en un pipeline completo.
"""
import numpy as np
import torch
from typing import Dict, Optional, Callable, Union
import time

# Imports del proyecto
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).parent.parent.parent))

from controller.controller_ia_models import ModelRegistry, get_registry
from controller.controller_ia_refiner import RefinementEngine, create_refiner_from_config


class IKPredictor:
    """
    Predictor unificado de cinemática inversa.
    Pipeline completo: MDN → Predicción → Refinamiento → Métricas
    """
    
    def __init__(self, 
                 robot_name: str,
                 mgd_function: Optional[Callable[[np.ndarray], np.ndarray]] = None,
                 use_refinement: bool = True,
                 device: str = 'cpu'):
        """
        Inicializa el predictor de IK.
        
        Args:
            robot_name: nombre del robot ('R700', 'UR5', 'PUMA', 'ENDO')
            mgd_function: FK opcional. Si es None, usa el POE heredado registrado.
            use_refinement: si True, aplica refinamiento post-predicción
            device: dispositivo para PyTorch ('cpu' o 'cuda')
        """
        self.robot_name = robot_name
        self.use_refinement = use_refinement
        self.device = device
        
        # Cargar registro y configuración
        self.registry = get_registry()
        self.config = self.registry.get_model_config(robot_name)
        self.io_contract = self.registry.get_io_contract(robot_name)
        self.kinematic_spec = None
        if mgd_function is None:
            from core.robotics import fk_poe

            self.kinematic_spec = self.registry.get_legacy_robot_spec(robot_name)
            self.mgd_function = (
                lambda q: fk_poe(
                    self.kinematic_spec,
                    np.asarray(q, dtype=float),
                )[:3, 3]
            )
            self.mgd_source = "legacy_identified_poe"
        else:
            self.mgd_function = mgd_function
            self.mgd_source = "explicit_callable"
        
        # Cargar modelo MDN
        self.model = self.registry.load_model(robot_name, device=device)
        self.model.eval()
        
        # Convertir a float64 para máxima precisión (crítico para errores < 1e-15 m)
        self.model = self.model.double()
        
        # Crear refiner si está habilitado
        if use_refinement:
            self.refiner = create_refiner_from_config(self.config, self.mgd_function)
        else:
            self.refiner = None
        
        # Dimensiones
        arch = self.config['architecture']
        self.input_dim = arch['input_dim']
        self.output_dim = arch['output_dim']
        self.num_mixtures = arch['num_mixtures']
        
        # Estadísticas
        self.stats = {
            'total_predictions': 0,
            'with_refinement': 0,
            'without_refinement': 0,
            'avg_time_mdn_ms': 0.0,
            'avg_time_refine_ms': 0.0,
            'avg_time_total_ms': 0.0
        }
    
    def _mdn_predict(self, pose: np.ndarray) -> np.ndarray:
        """
        Predicción usando el modelo MDN.
        Selecciona el modo más probable de la mezcla.
        
        Args:
            pose: pose cartesiana [x, y, z, ...] (input_dim elementos)
        
        Returns:
            q_predicted: configuración articular (output_dim elementos)
        """
        # Convertir a tensor
        if isinstance(pose, np.ndarray):
            pose_tensor = torch.tensor(pose, dtype=torch.float64).unsqueeze(0)  # float64 para precisión
        else:
            pose_tensor = pose.unsqueeze(0)
        
        pose_tensor = pose_tensor.to(self.device)
        
        # Forward pass
        with torch.no_grad():
            pi, mu, sigma = self.model(pose_tensor)
        
        # Seleccionar modo más probable
        top_pi_index = torch.argmax(pi[0])
        q_predicted = mu[0, top_pi_index]
        
        # Convertir a numpy
        q_predicted = q_predicted.cpu().numpy()
        
        return q_predicted
    
    def predict(self, 
                pose: Union[np.ndarray, list],
                return_metrics: bool = False,
                force_refinement: Optional[bool] = None) -> Union[np.ndarray, Dict]:
        """
        Predicción completa: MDN + Refinamiento opcional.
        
        Args:
            pose: pose cartesiana objetivo [x, y, z, ...] (input_dim elementos)
            return_metrics: si True, retorna dict con métricas detalladas
            force_refinement: None=usar config, True=forzar, False=desactivar
        
        Returns:
            Si return_metrics=False:
                q: configuración articular [output_dim]
            
            Si return_metrics=True:
                dict con:
                    - q_predicted: configuración final
                    - q_initial: predicción MDN sin refinar
                    - error_initial_mm: error antes de refinamiento
                    - error_final_mm: error después de refinamiento
                    - time_mdn_ms: tiempo predicción MDN
                    - time_refine_ms: tiempo refinamiento
                    - time_total_ms: tiempo total
                    - refinement_used: si se usó refinamiento
                    - success: si el proceso fue exitoso
        """
        # Validar dimensión de entrada
        pose = np.array(pose)
        if len(pose) != self.input_dim:
            features = ", ".join(self.io_contract.input_features)
            raise ValueError(
                f"{self.robot_name}: la pose debe contener {self.input_dim} elementos "
                f"({features}); se recibieron {len(pose)}"
            )
        
        # Determinar si usar refinamiento
        use_refine = self.use_refinement if force_refinement is None else force_refinement
        
        # Predicción MDN
        start_mdn = time.time()
        q_initial = self._mdn_predict(pose)
        time_mdn = (time.time() - start_mdn) * 1000  # a ms
        
        # Refinamiento opcional
        if use_refine and self.refiner is not None:
            start_refine = time.time()
            refine_result = self.refiner.refine(q_initial, pose[:3])  # Solo posición
            time_refine = (time.time() - start_refine) * 1000
            
            q_final = refine_result['q_refined']
            error_initial = refine_result['error_initial_mm']
            error_final = refine_result['error_final_mm']
            success = refine_result['success']
            
            self.stats['with_refinement'] += 1
        else:
            q_final = q_initial
            time_refine = 0.0
            
            # Calcular error sin refinamiento
            pose_predicted = self.mgd_function(q_final)
            error_initial = np.linalg.norm(pose_predicted[:3] - pose[:3]) * 1000
            error_final = error_initial
            success = True
            
            self.stats['without_refinement'] += 1
        
        time_total = time_mdn + time_refine
        
        # Actualizar estadísticas
        self.stats['total_predictions'] += 1
        self.stats['avg_time_mdn_ms'] += time_mdn
        self.stats['avg_time_refine_ms'] += time_refine
        self.stats['avg_time_total_ms'] += time_total
        
        # Retornar según formato solicitado
        if return_metrics:
            return {
                'q_predicted': q_final,
                'q_initial': q_initial,
                'error_initial_mm': error_initial,
                'error_final_mm': error_final,
                'time_mdn_ms': time_mdn,
                'time_refine_ms': time_refine,
                'time_total_ms': time_total,
                'refinement_used': use_refine and self.refiner is not None,
                'success': success,
                'kinematics_source': self.mgd_source,
                'kinematic_spec_id': (
                    self.kinematic_spec.id if self.kinematic_spec is not None else None
                ),
            }
        else:
            return q_final
    
    def predict_batch(self, 
                     poses: np.ndarray,
                     return_metrics: bool = False,
                     verbose: bool = False) -> Union[np.ndarray, Dict]:
        """
        Predicción por lotes.
        
        Args:
            poses: array de poses [N, input_dim]
            return_metrics: si True, retorna métricas detalladas
            verbose: si True, imprime progreso
        
        Returns:
            Si return_metrics=False:
                q_predictions: array [N, output_dim]
            
            Si return_metrics=True:
                dict con métricas agregadas
        """
        n_samples = len(poses)
        results = []
        
        for i in range(n_samples):
            result = self.predict(poses[i], return_metrics=True)
            results.append(result)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"Predicho {i+1}/{n_samples} muestras...")
        
        if return_metrics:
            # Compilar métricas
            q_predictions = np.array([r['q_predicted'] for r in results])
            q_initials = np.array([r['q_initial'] for r in results])
            errors_initial = np.array([r['error_initial_mm'] for r in results])
            errors_final = np.array([r['error_final_mm'] for r in results])
            times_mdn = np.array([r['time_mdn_ms'] for r in results])
            times_refine = np.array([r['time_refine_ms'] for r in results])
            times_total = np.array([r['time_total_ms'] for r in results])
            successes = np.array([r['success'] for r in results])
            
            return {
                'q_predictions': q_predictions,
                'q_initials': q_initials,
                'errors_initial_mm': errors_initial,
                'errors_final_mm': errors_final,
                'times_mdn_ms': times_mdn,
                'times_refine_ms': times_refine,
                'times_total_ms': times_total,
                'success_rate': np.mean(successes),
                'avg_error_initial_mm': np.mean(errors_initial),
                'avg_error_final_mm': np.mean(errors_final),
                'avg_time_mdn_ms': np.mean(times_mdn),
                'avg_time_refine_ms': np.mean(times_refine),
                'avg_time_total_ms': np.mean(times_total),
                'results': results
            }
        else:
            q_predictions = np.array([self.predict(pose) for pose in poses])
            return q_predictions
    
    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas del predictor.
        
        Returns:
            dict con estadísticas acumuladas
        """
        stats = self.stats.copy()
        
        if stats['total_predictions'] > 0:
            stats['avg_time_mdn_ms'] /= stats['total_predictions']
            stats['avg_time_refine_ms'] /= stats['total_predictions']
            stats['avg_time_total_ms'] /= stats['total_predictions']
        
        return stats
    
    def print_statistics(self):
        """Imprime estadísticas del predictor."""
        stats = self.get_statistics()
        
        print("=" * 60)
        print(f"Estadísticas del Predictor - {self.robot_name}")
        print("=" * 60)
        print(f"Total predicciones: {stats['total_predictions']}")
        print(f"Con refinamiento: {stats['with_refinement']}")
        print(f"Sin refinamiento: {stats['without_refinement']}")
        print(f"Tiempo promedio MDN: {stats['avg_time_mdn_ms']:.2f} ms")
        print(f"Tiempo promedio refinamiento: {stats['avg_time_refine_ms']:.2f} ms")
        print(f"Tiempo promedio total: {stats['avg_time_total_ms']:.2f} ms")
        print("=" * 60)
    
    def reset_statistics(self):
        """Reinicia las estadísticas del predictor."""
        self.stats = {
            'total_predictions': 0,
            'with_refinement': 0,
            'without_refinement': 0,
            'avg_time_mdn_ms': 0.0,
            'avg_time_refine_ms': 0.0,
            'avg_time_total_ms': 0.0
        }
    
    def get_info(self) -> Dict:
        """
        Obtiene información completa del predictor.
        
        Returns:
            dict con configuración y estado
        """
        return {
            'robot_name': self.robot_name,
            'device': self.device,
            'use_refinement': self.use_refinement,
            'input_dim': self.input_dim,
            'output_dim': self.output_dim,
            'input_features': list(self.io_contract.input_features),
            'input_units': list(self.io_contract.input_units),
            'output_joints': list(self.io_contract.output_joints),
            'canonical_dof': self.io_contract.canonical_dof,
            'partial_output': self.io_contract.is_partial,
            'canonical_mapping_status': self.io_contract.canonical_mapping_status,
            'kinematics_source': self.mgd_source,
            'kinematic_spec_id': (
                self.kinematic_spec.id if self.kinematic_spec is not None else None
            ),
            'num_mixtures': self.num_mixtures,
            'hidden_dim': getattr(self.model, 'hidden_dim', None),
            'model_loaded': self.model is not None,
            'refiner_loaded': self.refiner is not None,
            'statistics': self.get_statistics()
        }
    
    def __repr__(self) -> str:
        """Representación en string del predictor."""
        refine_status = "ON" if self.use_refinement else "OFF"
        return (f"IKPredictor(robot='{self.robot_name}', "
                f"input={self.input_dim}, output={self.output_dim}, "
                f"refinement={refine_status})")


def create_predictor(robot_name: str,
                    mgd_function: Optional[Callable] = None,
                    use_refinement: bool = True,
                    device: str = 'cpu') -> IKPredictor:
    """
    Factory para crear un predictor de IK.
    
    Args:
        robot_name: nombre del robot
        mgd_function: FK opcional; None usa el POE heredado del checkpoint
        use_refinement: si True, activa refinamiento
        device: dispositivo PyTorch
    
    Returns:
        IKPredictor configurado y listo
    
    Example:
        >>> from data.entrenamientos.PUMA.mgd_puma import MGD_PUMA
        >>> predictor = create_predictor('PUMA', MGD_PUMA)
        >>> q = predictor.predict([0.3, 0.3, 0.5])
    """
    return IKPredictor(robot_name, mgd_function, use_refinement, device)
