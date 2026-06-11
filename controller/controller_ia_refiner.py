"""
Motor de refinamiento para predicciones de cinemática inversa.
Utiliza scipy.optimize para refinar predicciones del MDN mediante optimización.
"""
import numpy as np
from scipy.optimize import minimize
from typing import Callable, Dict, Optional, Tuple
import time


class RefinementEngine:
    """
    Motor de optimización para refinar predicciones de IK.
    Utiliza funciones MGD como objetivo de optimización.
    """
    
    def __init__(self, 
                 mgd_function: Callable[[np.ndarray], np.ndarray],
                 method: str = 'Nelder-Mead',
                 tolerance: float = 1e-16,
                 max_iterations: Optional[int] = None,
                 position_only: bool = True):
        """
        Inicializa el motor de refinamiento.
        
        Args:
            mgd_function: función de cinemática directa MGD(q) -> pose
            method: método de optimización ('Nelder-Mead', 'Powell', 'BFGS', etc.)
            tolerance: tolerancia para la convergencia (default: 1e-16 para máxima precisión)
            max_iterations: número máximo de iteraciones (None = sin límite)
            position_only: si True, solo considera posición [x,y,z] en el error
        """
        self.mgd_function = mgd_function
        self.method = method
        self.tolerance = tolerance
        self.max_iterations = max_iterations
        self.position_only = position_only
        
        # Estadísticas
        self.stats = {
            'total_refinements': 0,
            'successful': 0,
            'failed': 0,
            'total_time': 0.0,
            'avg_error_before': 0.0,
            'avg_error_after': 0.0
        }
    
    def _objective_function(self, q: np.ndarray, target_pose: np.ndarray) -> float:
        """
        Función objetivo para la optimización.
        Calcula el error cartesiano entre la pose actual y la objetivo.
        
        Args:
            q: configuración articular
            target_pose: pose objetivo [x, y, z, ...] 
        
        Returns:
            error: error cartesiano (norma euclidiana)
        """
        try:
            current_pose = self.mgd_function(q)
            
            # Si position_only, solo usar primeros 3 elementos (x, y, z)
            if self.position_only:
                current_pose = current_pose[:3]
                target_pose = target_pose[:3]
            
            # Error como norma euclidiana
            error = np.sqrt(np.sum((current_pose - target_pose) ** 2))
            return error
        
        except Exception as e:
            # En caso de error en MGD, retornar valor alto
            return 1e10
    
    def refine(self, 
               q_initial: np.ndarray, 
               target_pose: np.ndarray,
               compute_initial_error: bool = True) -> Dict:
        """
        Refina una configuración articular usando optimización.
        
        Args:
            q_initial: configuración articular inicial (predicción MDN)
            target_pose: pose cartesiana objetivo
            compute_initial_error: si True, calcula error antes del refinamiento
        
        Returns:
            dict con:
                - q_refined: configuración articular refinada
                - error_initial: error antes del refinamiento (mm)
                - error_final: error después del refinamiento (mm)
                - time_ms: tiempo de refinamiento (ms)
                - success: si la optimización fue exitosa
                - iterations: número de iteraciones
                - message: mensaje del optimizador
        """
        # Iniciar timer
        start_time = time.time()
        
        # Error inicial
        if compute_initial_error:
            error_initial = self._objective_function(q_initial, target_pose) * 1000  # a mm
        else:
            error_initial = None
        
        # Ejecutar optimización
        try:
            # Convertir target_pose a numpy array si es necesario
            target_pose_np = np.asarray(target_pose)
            
            # Preparar opciones de optimización
            options = {}
            if self.max_iterations is not None:
                options['maxiter'] = self.max_iterations
            
            result = minimize(
                fun=self._objective_function,
                x0=q_initial,
                args=(target_pose_np,),
                method=self.method,
                tol=self.tolerance,
                options=options if options else None
            )
            
            q_refined = result.x
            error_final = result.fun * 1000  # a mm
            scipy_success = result.success
            iterations = result.nit if hasattr(result, 'nit') else None
            message = result.message if hasattr(result, 'message') else ''
            
            # Considerar exitoso si el error es suficientemente bajo
            # independientemente del flag de scipy (tolerancia: 0.01 mm)
            success = scipy_success or error_final < 0.01
            
        except Exception as e:
            # En caso de falla, retornar la configuración inicial
            q_refined = q_initial
            error_final = self._objective_function(q_initial, target_pose) * 1000
            success = False
            iterations = 0
            message = f"Error en optimización: {str(e)}"
        
        # Tiempo transcurrido
        elapsed_time = (time.time() - start_time) * 1000  # a ms
        
        # Actualizar estadísticas
        self.stats['total_refinements'] += 1
        if success:
            self.stats['successful'] += 1
        else:
            self.stats['failed'] += 1
        self.stats['total_time'] += elapsed_time
        
        if compute_initial_error and error_initial is not None:
            self.stats['avg_error_before'] += error_initial
            self.stats['avg_error_after'] += error_final
        
        # Resultado
        return {
            'q_refined': q_refined,
            'error_initial_mm': error_initial,
            'error_final_mm': error_final,
            'time_ms': elapsed_time,
            'success': success,
            'iterations': iterations,
            'message': message
        }
    
    def refine_batch(self, 
                     q_predictions: np.ndarray, 
                     target_poses: np.ndarray,
                     verbose: bool = False) -> Dict:
        """
        Refina un lote de predicciones.
        
        Args:
            q_predictions: array de configuraciones [N, dim_q]
            target_poses: array de poses objetivo [N, dim_pose]
            verbose: si True, imprime progreso
        
        Returns:
            dict con:
                - q_refined: array de configuraciones refinadas [N, dim_q]
                - errors_initial: errores iniciales [N]
                - errors_final: errores finales [N]
                - times_ms: tiempos de refinamiento [N]
                - success_rate: tasa de éxito
                - results: lista de resultados individuales
        """
        n_samples = len(q_predictions)
        results = []
        
        for i in range(n_samples):
            result = self.refine(q_predictions[i], target_poses[i])
            results.append(result)
            
            if verbose and (i + 1) % 10 == 0:
                print(f"Refinado {i+1}/{n_samples} muestras...")
        
        # Compilar resultados
        q_refined = np.array([r['q_refined'] for r in results])
        errors_initial = np.array([r['error_initial_mm'] for r in results])
        errors_final = np.array([r['error_final_mm'] for r in results])
        times_ms = np.array([r['time_ms'] for r in results])
        successes = np.array([r['success'] for r in results])
        
        success_rate = np.mean(successes)
        
        return {
            'q_refined': q_refined,
            'errors_initial_mm': errors_initial,
            'errors_final_mm': errors_final,
            'times_ms': times_ms,
            'success_rate': success_rate,
            'results': results
        }
    
    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas del motor de refinamiento.
        
        Returns:
            dict con estadísticas acumuladas
        """
        stats = self.stats.copy()
        
        # Calcular promedios
        if stats['total_refinements'] > 0:
            stats['success_rate'] = stats['successful'] / stats['total_refinements']
            stats['avg_time_ms'] = stats['total_time'] / stats['total_refinements']
            
            if stats['successful'] > 0:
                stats['avg_error_before'] /= stats['successful']
                stats['avg_error_after'] /= stats['successful']
            else:
                stats['avg_error_before'] = None
                stats['avg_error_after'] = None
        else:
            stats['success_rate'] = 0.0
            stats['avg_time_ms'] = 0.0
            stats['avg_error_before'] = None
            stats['avg_error_after'] = None
        
        return stats
    
    def reset_statistics(self):
        """Reinicia las estadísticas del motor."""
        self.stats = {
            'total_refinements': 0,
            'successful': 0,
            'failed': 0,
            'total_time': 0.0,
            'avg_error_before': 0.0,
            'avg_error_after': 0.0
        }
    
    def print_statistics(self):
        """Imprime estadísticas del motor de refinamiento."""
        stats = self.get_statistics()
        
        print("=" * 60)
        print("Estadísticas de Refinamiento")
        print("=" * 60)
        print(f"Total refinamientos: {stats['total_refinements']}")
        print(f"Exitosos: {stats['successful']}")
        print(f"Fallidos: {stats['failed']}")
        print(f"Tasa de éxito: {stats['success_rate']:.2%}")
        print(f"Tiempo promedio: {stats['avg_time_ms']:.2f} ms")
        
        if stats['avg_error_before'] is not None:
            print(f"Error promedio antes: {stats['avg_error_before']:.4f} mm")
            print(f"Error promedio después: {stats['avg_error_after']:.4f} mm")
            
            if stats['avg_error_before'] > 0:
                improvement = (1 - stats['avg_error_after'] / stats['avg_error_before']) * 100
                print(f"Mejora: {improvement:.2f}%")
        
        print("=" * 60)


def create_refiner_from_config(config: dict, mgd_function: Callable) -> RefinementEngine:
    """
    Crea un motor de refinamiento desde la configuración del registro.
    
    Args:
        config: configuración del robot (debe tener sección 'refinement')
        mgd_function: función MGD correspondiente al robot
    
    Returns:
        RefinementEngine configurado
    
    Example:
        >>> from controller.controller_ia_models import get_config
        >>> from data.entrenamientos.R700.mgd_r700 import MGD_R700
        >>> config = get_config('R700')
        >>> refiner = create_refiner_from_config(config, MGD_R700)
    """
    ref_config = config.get('refinement', {})
    
    return RefinementEngine(
        mgd_function=mgd_function,
        method=ref_config.get('method', 'Nelder-Mead'),
        tolerance=ref_config.get('tolerance', 1e-16),
        max_iterations=ref_config.get('max_iterations', None),
        position_only=True  # Por defecto solo posición
    )
