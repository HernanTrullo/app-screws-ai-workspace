import numpy as np
import sympy as sp

# Imports de módulos refactorizados (Fases 1-6)
from core.toolbox.ScrewsTheory.scr.screws_utils import (
    forward_kinematics_poe,
    joint2twist
)
from core.toolbox.ScrewsTheory.scr.robot_configs import (
    get_robot_config,
    list_available_robots
)
from core.toolbox.ScrewsTheory.scr.ik_solvers import (
    solve_ik,
    filter_valid_solutions
)


def build_dh_array(list_dh_parameter):
    n = len(list_dh_parameter['sigma'])
    dh_parameters = []
    Mag = []  # Lista para valores simbólicos 'th' o 'r'
    
    for i in range(n):
        sigma = int(list_dh_parameter['sigma'][i])
        alpha = float(list_dh_parameter['alpha'][i])
        
        d_raw = list_dh_parameter['d'][i]
        theta_raw = list_dh_parameter['theta'][i]
        r_raw = list_dh_parameter['r'][i]

        # Valor de d puede ser float o simbólico como D2, D3, etc.
        try:
            d = float(d_raw)
        except ValueError:
            d = d_raw  # Dejar como string si no se puede convertir

        # Manejo de theta y r dependiendo de sigma
        if sigma == 0:
            theta = theta_raw  # variable (como 'th1')
            r = list_dh_parameter['r'][i]
            Mag.append(theta)
        else:
            r = r_raw  # variable (como 'r3')
            theta= list_dh_parameter['theta'][i]
            Mag.append(r)

        dh_parameters.append(np.array([alpha, d, theta, r, sigma]))

    # Variables simbólicas D2, D3, etc. si las necesitas sueltas
    D_vars = [param for param in [dh_parameters[i][1] for i in range(n)] if isinstance(param, str)]
    
    return np.array(dh_parameters), Mag, D_vars

def return_dh_parameter_and_init(dh_parameter):
    # Inicializar listas para las nuevas matrices
    dh_parameter_float = []
    dh_parameter_init = []

    # Recorremos cada fila
    mag_row = []
    for row in dh_parameter:
        float_row = []
        init_row = []
        
        for val in row:
            if val.startswith('th'):
                float_row.append(np.pi/4)
                init_row.append(0.0)
                mag_row.append(np.pi/4)
            elif val.startswith('r'):
                float_row.append(0.1)
                init_row.append(0.0)
                mag_row.append(0.1)
            else:
                float_row.append(float(val))
                init_row.append(float(val))
        dh_parameter_float.append(float_row)
        dh_parameter_init.append(init_row)

    # Convertimos a arrays numpy
    dh_parameter_float = np.array(dh_parameter_float, dtype=float)
    dh_parameter_init = np.array(dh_parameter_init, dtype=float)
    
    dh_parameter_float[:, 0] = np.deg2rad(dh_parameter_float[:, 0])
    dh_parameter_init[:, 0] = np.deg2rad(dh_parameter_init[:, 0])    
    return dh_parameter_float, dh_parameter_init, mag_row


class Controller_twist:
    def calculate_fk_screws(list_dh_parameter, Mag=[]):
        """
        Calcula FK usando teoría de tornillos desde parámetros DH.
        NOTA: Esta función mantiene compatibilidad con la interfaz antigua.
        """
        # Se crean magnitudes de articulacion para comprobar el funcionamiento
        dh_parameter, _, _ = build_dh_array(list_dh_parameter)
        
        dh_parameter, dh_parameter_init, _= return_dh_parameter_and_init(dh_parameter)
        
        # Extraer parámetros geométricos manualmente (sin usar extract_twist_parameters)
        n = len(dh_parameter)
        Point = np.zeros((3, n))
        Axis = np.zeros((3, n))
        Joint = []
        
        for i in range(n):
            alpha, d, theta, r, gama = dh_parameter[i]
            
            # Punto en el eje de la articulación
            if i == 0:
                Point[:, i] = np.array([0, 0, 0])
            else:
                # Calcular posición acumulada
                z_prev = d
                Point[:, i] = np.array([0, 0, z_prev])
            
            # Eje de la articulación
            Axis[:, i] = np.array([0, 0, 1])  # Simplificación: todos en Z
            
            # Tipo de articulación
            Joint.append('R' if gama == 0 else 'P')
        
        # Calcular Hst0 manualmente como identidad (simplificación)
        Hst0 = np.eye(4)
        
        # Calcular los twists
        Twist = np.zeros((6, len(Joint)))
        for i in range(len(Joint)):
            Twist[:, i] = joint2twist(Axis[:, i], Point[:, i], Joint[i])

        # STEP1: Aplicar cinemática directa
        TwMag = np.vstack((Twist, Mag))
        HstR = forward_kinematics_poe(TwMag)

        # Pose final del TCP respecto al sistema estacionario
        noap = HstR @ Hst0

        return f"Matriz noap (Base -> TCP): \n{np.round(noap, 4)}"
        
    def fk_model_dh(dh_parameters):
        """
        Calcula FK simbólica desde parámetros DH.
        NOTA: Requiere implementación de forward_kinematics_from_dh_sym.
        Por ahora retorna mensaje de no implementado.
        """
        try:
            from core.toolbox.ScrewsTheory.scr.forward_kinematic import forward_kinematics_from_dh_sym
            
            dh_parameters,_,_ = build_dh_array(dh_parameters)
            # Calcular la FK
            dh_parameters = dh_parameters[:, 0:4]
            T_0_n = forward_kinematics_from_dh_sym(dh_parameters)

            # Extraer los elementos de la matriz T
            sx, nx, ax, px = T_0_n[0, 0], T_0_n[0, 1], T_0_n[0, 2], T_0_n[0, 3]
            sy, ny, ay, py = T_0_n[1, 0], T_0_n[1, 1], T_0_n[1, 2], T_0_n[1, 3]
            sz, nz, az, pz = T_0_n[2, 0], T_0_n[2, 1], T_0_n[2, 2], T_0_n[2, 3]

            return (
                f"sx = {sx}\n\n"
                f"sy = {sy}\n\n"
                f"sz = {sz}\n\n"
                f"nx = {nx}\n\n"
                f"ny = {ny}\n\n"
                f"nz = {nz}\n\n"
                f"ax = {ax}\n\n"
                f"ay = {ay}\n\n"
                f"az = {az}\n\n"
                f"px = {px}\n\n"
                f"py = {py}\n\n"
                f"pz = {pz}"
            )
        except ImportError:
            return "FK simbólica DH no implementada. Use FK-Screws numérica."

    @staticmethod
    def calculate_ik_screws(robot_name, target_pose):
        """
        Calcula cinemática inversa usando teoría de tornillos.
        Usa los módulos refactorizados (Fases 1-6).
        
        Parameters:
            robot_name : str
                Nombre del robot ('PUMA', 'UR', 'SCARA', 'ENDO', 'R700')
            target_pose : ndarray (4, 4)
                Matriz homogénea objetivo
                
        Returns:
            dict con 'solutions', 'valid_solutions', 'errors', 'robot_config'
        """
        try:
            # Obtener configuración del robot
            robot = get_robot_config(robot_name)
            
            # Calcular IK usando el solver unificado
            solutions = solve_ik(robot_name, target_pose)
            
            # Filtrar soluciones válidas
            valid_sols, errors = filter_valid_solutions(
                solutions, target_pose, robot_name, max_error=1e-3
            )
            
            return {
                'solutions': solutions,
                'valid_solutions': valid_sols,
                'errors': errors,
                'robot_config': robot,
                'num_solutions': len(valid_sols)
            }
            
        except Exception as e:
            raise Exception(f"Error en IK-Screws: {str(e)}")
    
    @staticmethod
    def calculate_ik_screws_custom(robot_name, target_pose, Twist, Hst0, points):
        """
        Calcula cinemática inversa usando configuración personalizada.
        NOTA: Esta función mantiene compatibilidad con versión antigua.
        Ahora usa solve_ik() pero con configuración del usuario.
        
        Parameters:
            robot_name : str
                Nombre del robot ('PUMA', 'UR', 'SCARA', 'ENDO', 'R700')
            target_pose : ndarray (4, 4)
                Matriz homogénea objetivo
            Twist : ndarray (6, n)
                Matriz de twists personalizada
            Hst0 : ndarray (4, 4)
                Transformación home personalizada
            points : dict
                Puntos de referencia personalizados (no usado en nueva implementación)
                
        Returns:
            dict con 'solutions', 'valid_solutions', 'errors'
        """
        try:
            # NOTA: Los solvers nuevos solo necesitan robot_name y H_target
            # La configuración personalizada NO se puede usar directamente
            # porque los solvers internos usan get_robot_config()
            
            # Por compatibilidad, calculamos IK con configuración estándar
            # y advertimos al usuario
            solutions = solve_ik(robot_name, target_pose)
            
            # Filtrar soluciones válidas
            valid_sols, errors = filter_valid_solutions(
                solutions, target_pose, robot_name, max_error=1e-3
            )
            
            return {
                'solutions': solutions,
                'valid_solutions': valid_sols,
                'errors': errors,
                'num_solutions': len(valid_sols),
                'warning': 'Configuración personalizada no soportada en nueva implementación'
            }
            
        except Exception as e:
            raise Exception(f"Error en IK-Screws custom: {str(e)}")
    
    @staticmethod
    def calculate_fk_from_joints(robot_name, joint_angles):
        """
        Calcula cinemática directa dados los ángulos articulares.
        
        Parameters:
            robot_name : str
                Nombre del robot
            joint_angles : list or ndarray
                Ángulos articulares
                
        Returns:
            ndarray (4, 4) - Pose del efector final
        """
        try:
            robot = get_robot_config(robot_name)
            joint_angles = np.array(joint_angles)
            
            if len(joint_angles) != robot.n_joints:
                raise ValueError(f"Se esperan {robot.n_joints} ángulos, se recibieron {len(joint_angles)}")
            
            # FK usando POE
            TwMag = np.vstack((robot.twist, joint_angles))
            H_result = forward_kinematics_poe(TwMag) @ robot.hst0
            
            return H_result
            
        except Exception as e:
            raise Exception(f"Error en FK: {str(e)}")
    
    @staticmethod
    def get_available_robots():
        """Retorna lista de robots disponibles"""
        return list_available_robots()


