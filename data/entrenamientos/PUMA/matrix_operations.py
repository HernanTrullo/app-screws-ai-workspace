from scipy.spatial.transform import Rotation as R

def rotm2euler(R_matrix, mod= 'zyx'):
    """_summary_

    Args:
        R_matrix (_type_): _description_
    
    Descripción: 
    La seguiente función calcula los angulos de euler a partor de la matriz de rotación
    
    Entradas:
    R_matrix, es la matriz de rotacion de 3x3
    mod: 'xyz' , 'yxz' , 'zyx'
    
    Salida:
    Los ngulos de euler 
    """
    
    # Crear un objeto Rotation a partir de la matriz de rotación
    rotation = R.from_matrix(R_matrix)
    euler_angles = rotation.as_euler(mod, degrees=True)
    
    return euler_angles    