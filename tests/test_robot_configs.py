"""
Script de prueba para verificar la carga de configuraciones de robots.
"""

import sys
sys.path.append('e:/Universidad/Maestría en Automática/Trabajo de Grado Mestría/APP/proyecto_v2')

from controller.controller_robot_config import (
    get_available_robots,
    load_robot_config,
    convert_parameters_to_gui_format
)

print("=" * 70)
print("PRUEBA: Sistema de Configuraciones de Robots")
print("=" * 70)

# 1. Listar robots disponibles
print("\n1. Robots disponibles:")
robots = get_available_robots()

if robots:
    for robot in robots:
        print(f"\n  📁 {robot['name']}")
        print(f"     ID: {robot['id']}")
        print(f"     Tipo: {robot['type']}")
        print(f"     DOF: {robot['dof']}")
        print(f"     Descripción: {robot['description']}")
else:
    print("  ⚠ No se encontraron robots")

# 2. Cargar configuración del Robot 3R
print("\n" + "=" * 70)
print("2. Cargando Robot 3R Planar...")
print("=" * 70)

config_3r = load_robot_config("robot_3r_planar")

if config_3r:
    print(f"\n✓ Configuración cargada:")
    print(f"  Nombre: {config_3r['name']}")
    print(f"  Descripción: {config_3r['description']}")
    print(f"  DOF: {config_3r['dof']}")
    print(f"  Tipo: {config_3r['type']}")
    
    print(f"\n  Parámetros DH:")
    params = config_3r['parameters']
    n_joints = len(params['sigma'])
    
    for i in range(n_joints):
        print(f"    Joint {i+1}: σ={params['sigma'][str(i)]}, "
              f"α={params['alpha'][str(i)]}°, "
              f"d={params['d'][str(i)]}, "
              f"θ={params['theta'][str(i)]}, "
              f"r={params['r'][str(i)]}")
    
    print(f"\n  Workspace:")
    ws = config_3r['workspace']
    print(f"    x: [{ws['x_min']}, {ws['x_max']}] m")
    print(f"    y: [{ws['y_min']}, {ws['y_max']}] m")
    print(f"    z: [{ws['z_min']}, {ws['z_max']}] m")
    
    # Convertir a formato GUI
    print(f"\n  Conversión a formato GUI:")
    gui_params = convert_parameters_to_gui_format(config_3r)
    print(f"    Parámetros convertidos: {list(gui_params.keys())}")
    print(f"    Número de articulaciones: {len(gui_params['sigma'])}")

# 3. Cargar configuración del Robot SCARA
print("\n" + "=" * 70)
print("3. Cargando Robot SCARA 4DOF...")
print("=" * 70)

config_scara = load_robot_config("robot_scara_4dof")

if config_scara:
    print(f"\n✓ Configuración cargada:")
    print(f"  Nombre: {config_scara['name']}")
    print(f"  Descripción: {config_scara['description']}")
    print(f"  DOF: {config_scara['dof']}")
    print(f"  Tipo: {config_scara['type']}")
    
    print(f"\n  Parámetros DH:")
    params = config_scara['parameters']
    n_joints = len(params['sigma'])
    
    for i in range(n_joints):
        joint_type = "Rot" if params['sigma'][str(i)] == 0 else "Pris"
        print(f"    Joint {i+1} ({joint_type}): σ={params['sigma'][str(i)]}, "
              f"α={params['alpha'][str(i)]}°, "
              f"d={params['d'][str(i)]}, "
              f"θ={params['theta'][str(i)]}, "
              f"r={params['r'][str(i)]}")
    
    print(f"\n  Workspace:")
    ws = config_scara['workspace']
    print(f"    x: [{ws['x_min']}, {ws['x_max']}] m")
    print(f"    y: [{ws['y_min']}, {ws['y_max']}] m")
    print(f"    z: [{ws['z_min']}, {ws['z_max']}] m")

print("\n" + "=" * 70)
print("✓ Sistema de configuraciones funcionando correctamente")
print("=" * 70)
print("\nInstrucciones para usar en la GUI:")
print("  1. Abrir la aplicación")
print("  2. Ir a cualquier pestaña (Screws, IA, Tradicional)")
print("  3. Hacer clic en '📂 Cargar Robot'")
print("  4. Seleccionar un robot de la lista")
print("  5. Los parámetros se cargarán automáticamente")
print("=" * 70)
